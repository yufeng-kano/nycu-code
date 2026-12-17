"""Describe DermaMNIST images with a Claude vision model through the Anthropic API.

Each image gets one or two short, purely visual English sentences (no class, no
diagnosis). The model never sees the class: requests carry only the pixels,
"Image i:" labels and the prompt in configs/describe_prompt.txt.

Output: one JSON line per described image appended to --out:
    {"path", "label", "text", "model", "seconds", "input_tokens", "output_tokens",
     "images_per_call", "siglip_tokens"}
With --images_per_call K > 1 one request describes K images; seconds and tokens
are the per-image share of that request. In --batch mode seconds is null.

Resumable: images already in --out are skipped. Refusals, malformed answers and
descriptions that break the rules (too long for SigLIP 2, diagnosis terms) go to
<out>.errors.jsonl and are retried on the next run. --batch uses the Message
Batches API (50 % price, results within 24 h), split into batches of at most
--batch_max_mb; the batch ids are kept in <out>.batch.json, so a rerun polls the
same batches instead of submitting again.

The API key comes from ANTHROPIC_API_KEY, which scripts/run.sh loads from .env.

Run from the project root, for example:
    scripts/run.sh dermadrift.describe --split_dir data/dermamnist/train \
        --out data/text/descriptions_trial.jsonl --limit 10 --images_per_call 1
"""

import argparse
import base64
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import anthropic
from anthropic.types import Message
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from transformers import Siglip2Tokenizer

PROMPT_PATH = Path("configs/describe_prompt.txt")
# Siglip2Tokenizer lowercases like SigLIP 2 training; AutoTokenizer fails for this
# checkpoint on transformers 5.2.0. Counts include the EOS token.
SIGLIP_TOKENIZER = "google/siglip2-base-patch16-224"
SIGLIP_MAX_TOKENS = 64
MAX_WORDS = 45
# Claude bills an image as ceil(w / 28) * ceil(h / 28) visual tokens (vision docs).
VISUAL_TOKENS_224 = 8 * 8
# Class names, short names, lay terms and judgements the description must not contain.
DIAGNOSIS_TERMS = re.compile(
    pattern=r"\b(akiec|bcc|bkl|df|mel|nv|vasc|actinic|kerato\w*|carcinoma\w*"
    r"|basal cell|intraepithelial|dermatofibroma\w*|melanoma\w*|melanocytic"
    r"|nev(us|i)|naev(us|i)|moles?|angioma\w*|hemangioma\w*|haemangioma\w*"
    r"|seborrh\w*|lentig\w*|malignan\w*|benign|cancer\w*|tumou?r\w*|diagnos\w*"
    r"|suspicious|lesions?\s+like)\b",
    flags=re.IGNORECASE,
)
BOILERPLATE_TERMS = re.compile(
    pattern=r"(as an ai|i cannot|i can't|i am unable|i'm unable|medical advice"
    r"|consult|dermatologist|the image shows|this image shows)",
    flags=re.IGNORECASE,
)
# Errors that hit every request the same way: stop the run instead of recording
# one error line per image.
FATAL_ERRORS = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
    anthropic.BadRequestError,
    anthropic.EnforcedSpendLimitReachedError,
)


def select_images(split_dir: Path, limit: int) -> list[Path]:
    """Interleave the sorted files of every class folder (round robin), so the
    first 7 images cover all classes; keep the first `limit` (0 = all)."""
    per_class = [
        sorted(folder.glob("*.png"))
        for folder in sorted(split_dir.iterdir())
        if folder.is_dir()
    ]
    order = [
        files[i]
        for i in range(max(len(files) for files in per_class))
        for files in per_class
        if i < len(files)
    ]
    return order[:limit] if limit > 0 else order


def build_params(
    paths: list[Path], model: str, prompt: str
) -> MessageCreateParamsNonStreaming:
    """One request that describes `paths` in order. Only pixels and indices are sent."""
    content: list[dict] = []
    for index, path in enumerate(paths, start=1):
        content.append({"type": "text", "text": f"Image {index}:"})
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(path.read_bytes()).decode(
                        encoding="ascii"
                    ),
                },
            }
        )
    content.append({"type": "text", "text": prompt})
    schema = {
        "type": "object",
        "properties": {
            "descriptions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "image": {"type": "integer"},
                        "text": {"type": "string"},
                    },
                    "required": ["image", "text"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["descriptions"],
        "additionalProperties": False,
    }
    # Claude Opus 5.5 always thinks (thinking cannot be disabled) and thinking is
    # billed as output, so effort is set to low. No temperature, no prefill.
    return MessageCreateParamsNonStreaming(
        model=model,
        max_tokens=2000 + 600 * len(paths),
        messages=[{"role": "user", "content": content}],
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": schema},
        },
    )


def check_text(text: str, tokenizer: Siglip2Tokenizer) -> tuple[str | None, int]:
    """Return (error or None, SigLIP 2 token count including EOS)."""
    siglip_tokens = len(tokenizer(text)["input_ids"])
    if not text.strip():
        return "empty description", siglip_tokens
    if len(text.split()) > MAX_WORDS:
        return f"too many words ({len(text.split())} > {MAX_WORDS})", siglip_tokens
    if siglip_tokens > SIGLIP_MAX_TOKENS:
        return (
            f"too many SigLIP tokens ({siglip_tokens} > {SIGLIP_MAX_TOKENS})",
            siglip_tokens,
        )
    if match := DIAGNOSIS_TERMS.search(text):
        return f"diagnosis term {match.group(0)!r}", siglip_tokens
    if match := BOILERPLATE_TERMS.search(text):
        return f"boilerplate {match.group(0)!r}", siglip_tokens
    return None, siglip_tokens


def parse_message(
    message: Message,
    paths: list[Path],
    model: str,
    seconds: float | None,
    tokenizer: Siglip2Tokenizer,
) -> tuple[list[dict], list[dict]]:
    """Turn one response into (records, errors), one entry per image of the request."""
    k = len(paths)
    now = datetime.now(tz=UTC).isoformat(timespec="seconds")
    raw = "".join(block.text for block in message.content if block.type == "text")

    def call_error(error: str, detail: str) -> tuple[list[dict], list[dict]]:
        errors = [
            {
                "path": str(p),
                "error": error,
                "detail": detail[:2000],
                "model": model,
                "images_per_call": k,
                "time": now,
            }
            for p in paths
        ]
        return [], errors

    if message.stop_reason == "refusal":
        details = message.stop_details
        detail = (
            f"category={details.category} explanation={details.explanation}"
            if details
            else ""
        )
        return call_error(error="refusal", detail=f"{detail} text={raw}")
    if message.stop_reason != "end_turn":
        return call_error(error=f"stop_reason {message.stop_reason}", detail=raw)
    try:
        items = json.loads(raw)["descriptions"]
        indices = [item["image"] for item in items]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        return call_error(error=f"malformed JSON ({exc!r})", detail=raw)
    if indices != list(range(1, k + 1)):
        return call_error(
            error=f"wrong count or order (expected images 1..{k})", detail=raw
        )

    records, errors = [], []
    for path, item in zip(paths, items, strict=True):
        text = " ".join(str(item["text"]).split())
        error, siglip_tokens = check_text(text=text, tokenizer=tokenizer)
        if error is not None:
            errors.append(
                {
                    "path": str(path),
                    "error": error,
                    "detail": text,
                    "model": model,
                    "images_per_call": k,
                    "time": now,
                }
            )
            continue
        records.append(
            {
                "path": str(path),
                "label": int(path.parent.name.split("_")[0]),
                "text": text,
                "model": message.model,
                "seconds": None if seconds is None else round(seconds / k, 3),
                "input_tokens": message.usage.input_tokens / k,
                "output_tokens": message.usage.output_tokens / k,
                "images_per_call": k,
                "siglip_tokens": siglip_tokens,
            }
        )
    return records, errors


def split_batches(
    params: list[MessageCreateParamsNonStreaming],
    chunks: list[list[Path]],
    max_mb: int,
) -> list[list[tuple[MessageCreateParamsNonStreaming, list[Path]]]]:
    """Group requests into Message Batches of at most `max_mb` MB of request JSON."""
    parts: list[list[tuple[MessageCreateParamsNonStreaming, list[Path]]]] = [[]]
    part_bytes = 0
    for p, chunk in zip(params, chunks, strict=True):
        size = len(json.dumps(p))
        if parts[-1] and part_bytes + size > max_mb * 1_000_000:
            parts.append([])
            part_bytes = 0
        parts[-1].append((p, chunk))
        part_bytes += size
    return parts if parts[0] else []


def append_lines(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open(mode="a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def run_sync(
    chunks: list[list[Path]],
    params: list[MessageCreateParamsNonStreaming],
    args: argparse.Namespace,
    tokenizer: Siglip2Tokenizer,
    errors_path: Path,
) -> int:
    """Send the requests with `args.workers` threads. Return the number of errors."""
    client = anthropic.Anthropic(max_retries=6)

    def call(chunk_params: MessageCreateParamsNonStreaming) -> tuple[Message, float]:
        start = time.perf_counter()
        message = client.messages.create(**chunk_params)
        return message, time.perf_counter() - start

    n_errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(call, p): chunk for p, chunk in zip(params, chunks, strict=True)
        }
        for future in as_completed(futures):
            chunk = futures[future]
            try:
                message, seconds = future.result()
            except FATAL_ERRORS as exc:
                for pending in futures:
                    pending.cancel()
                print(
                    f"fatal API error, stopping: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                raise SystemExit(1) from exc
            except anthropic.APIError as exc:
                now = datetime.now(tz=UTC).isoformat(timespec="seconds")
                errors = [
                    {
                        "path": str(p),
                        "error": type(exc).__name__,
                        "detail": str(exc)[:2000],
                        "model": args.model,
                        "images_per_call": len(chunk),
                        "time": now,
                    }
                    for p in chunk
                ]
                append_lines(path=errors_path, rows=errors)
                n_errors += len(errors)
                print(
                    f"[call] K={len(chunk)} API error {type(exc).__name__}", flush=True
                )
                continue
            records, errors = parse_message(
                message=message,
                paths=chunk,
                model=args.model,
                seconds=seconds,
                tokenizer=tokenizer,
            )
            append_lines(path=args.out, rows=records)
            append_lines(path=errors_path, rows=errors)
            n_errors += len(errors)
            print(
                f"[call] K={len(chunk)} seconds={seconds:.2f} input_tokens={message.usage.input_tokens} "
                f"output_tokens={message.usage.output_tokens} ok={len(records)} errors={len(errors)}",
                flush=True,
            )
    return n_errors


def run_batch(
    chunks: list[list[Path]],
    params: list[MessageCreateParamsNonStreaming],
    args: argparse.Namespace,
    tokenizer: Siglip2Tokenizer,
    errors_path: Path,
) -> int:
    """Submit (or resume) Message Batches, poll until all end, write the results.
    A batch holds at most 256 MB, so the requests are split into parts of at most
    --batch_max_mb each. Return the number of errors."""
    client = anthropic.Anthropic(max_retries=6)
    state_path = args.out.with_suffix(".batch.json")
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"resuming {len(state['batches'])} batches from {state_path}")
    else:
        if not chunks:
            return 0
        state = {"model": args.model, "batches": []}
        for part in split_batches(
            params=params, chunks=chunks, max_mb=args.batch_max_mb
        ):
            # custom_id: file stem of the first image of the request (unique within a split).
            batch = client.messages.batches.create(
                requests=[
                    Request(custom_id=chunk[0].stem, params=p) for p, chunk in part
                ]
            )
            state["batches"].append(
                {
                    "batch_id": batch.id,
                    "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
                    "requests": {
                        chunk[0].stem: [str(path) for path in chunk]
                        for _, chunk in part
                    },
                }
            )
            # Saved after every submission, so a crash never loses a submitted batch id.
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(
                f"submitted batch {batch.id} ({len(part)} requests), state in {state_path}"
            )

    while True:
        statuses = []
        for entry in state["batches"]:
            batch = client.messages.batches.retrieve(entry["batch_id"])
            counts = batch.request_counts
            print(
                f"[batch] {batch.id} {batch.processing_status} processing={counts.processing} "
                f"succeeded={counts.succeeded} errored={counts.errored} canceled={counts.canceled} "
                f"expired={counts.expired}",
                flush=True,
            )
            statuses.append(batch.processing_status)
        if all(status == "ended" for status in statuses):
            break
        time.sleep(args.poll_seconds)

    n_errors = 0
    now = datetime.now(tz=UTC).isoformat(timespec="seconds")
    done = set()
    if args.out.exists():
        lines = args.out.read_text(encoding="utf-8").splitlines()
        done = {json.loads(line)["path"] for line in lines if line}
    results = [
        (result, entry["requests"])
        for entry in state["batches"]
        for result in client.messages.batches.results(entry["batch_id"])
    ]
    for result, requests in results:
        chunk = [Path(p) for p in requests[result.custom_id]]
        if result.result.type == "succeeded":
            records, errors = parse_message(
                message=result.result.message,
                paths=chunk,
                model=state["model"],
                seconds=None,
                tokenizer=tokenizer,
            )
        else:
            detail = (
                str(result.result.error.error)
                if result.result.type == "errored"
                else ""
            )
            records = []
            errors = [
                {
                    "path": str(p),
                    "error": f"batch {result.result.type}",
                    "detail": detail[:2000],
                    "model": state["model"],
                    "images_per_call": len(chunk),
                    "time": now,
                }
                for p in chunk
            ]
        # A run interrupted while writing results leaves the state file behind;
        # on the rerun, rows already written are not written again.
        records = [r for r in records if r["path"] not in done]
        errors = [e for e in errors if e["path"] not in done]
        append_lines(path=args.out, rows=records)
        append_lines(path=errors_path, rows=errors)
        n_errors += len(errors)
    state_path.unlink()
    return n_errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split_dir", type=Path, default=Path("data/dermamnist/train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="first N images in round-robin class order; 0 = all",
    )
    parser.add_argument("--images_per_call", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--batch_max_mb",
        type=int,
        default=200,
        help="request bytes per Message Batch (API limit 256 MB)",
    )
    parser.add_argument(
        "--batch", action="store_true", help="use the Message Batches API"
    )
    parser.add_argument("--poll_seconds", type=int, default=60)
    parser.add_argument(
        "--dry_run", action="store_true", help="build the requests, call nothing"
    )
    args = parser.parse_args()

    prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
    selected = select_images(split_dir=args.split_dir, limit=args.limit)
    done = set()
    if args.out.exists():
        done = {
            json.loads(line)["path"]
            for line in args.out.read_text(encoding="utf-8").splitlines()
            if line
        }
    pending = [p for p in selected if str(p) not in done]
    k = args.images_per_call
    chunks = [pending[i : i + k] for i in range(0, len(pending), k)]
    params = [
        build_params(paths=chunk, model=args.model, prompt=prompt) for chunk in chunks
    ]
    print(
        f"selected={len(selected)} done={len(done)} pending={len(pending)} requests={len(chunks)} K={k}"
    )

    if args.dry_run:
        # Text and structured-output overhead fitted to the trial on claude-opus-5-5
        # (usage.input_tokens was 711 for K=1 and 1368 for K=10); visual tokens exact.
        prompt_tokens = 640 + 6 * k
        sizes = [len(json.dumps(p)) for p in params]
        n_batches = len(
            split_batches(params=params, chunks=chunks, max_mb=args.batch_max_mb)
        )
        print(
            f"--batch would submit {n_batches} Message Batches of <= {args.batch_max_mb} MB"
        )
        print(
            f"classes in selection: {sorted({int(p.parent.name.split('_')[0]) for p in pending})}"
        )
        print(
            f"request JSON bytes: min={min(sizes, default=0)} max={max(sizes, default=0)} total={sum(sizes)}"
        )
        print(
            f"estimated input tokens per request: {VISUAL_TOKENS_224 * k} visual + ~{prompt_tokens} text "
            f"= ~{VISUAL_TOKENS_224 * k + prompt_tokens}; total ~{len(chunks) * (VISUAL_TOKENS_224 * k + prompt_tokens)}"
        )
        if params:
            shown = json.loads(json.dumps(params[0]))
            for block in shown["messages"][0]["content"]:
                if block["type"] == "image":
                    block["source"]["data"] = (
                        f"<{len(block['source']['data'])} base64 chars>"
                    )
            print(json.dumps(shown, indent=2))
        return

    tokenizer = Siglip2Tokenizer.from_pretrained(SIGLIP_TOKENIZER)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    errors_path = args.out.with_suffix(".errors.jsonl")
    run = run_batch if args.batch else run_sync
    n_errors = run(
        chunks=chunks,
        params=params,
        args=args,
        tokenizer=tokenizer,
        errors_path=errors_path,
    )
    print(f"finished: errors={n_errors} (in {errors_path}); rerun to retry them")


if __name__ == "__main__":
    main()
