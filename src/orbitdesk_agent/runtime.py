"""The model boundary.

Every call into a neural network in this project goes through the `Runtime`
protocol. That buys three things:

1. **Separation of concerns.** Nodes contain policy; the runtime contains
   inference. Nothing in `nodes.py` imports `torch`.
2. **Testability.** `StubRuntime` implements the same protocol with deterministic
   arithmetic, so graph-routing tests run in milliseconds with no model
   downloads and no dependence on generated wording.
3. **Hardware portability.** Device selection and dtype live in one place.
"""

from __future__ import annotations

import logging
import re
import time
import zlib
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .config import (
    EMBEDDING_MODEL,
    GENERATOR_MODEL,
    GENERATOR_MODEL_FAST,
    RERANKER_MODEL,
    SETTINGS,
    ModelPin,
)

log = logging.getLogger("orbitdesk.runtime")


@runtime_checkable
class Runtime(Protocol):
    """What the graph is allowed to ask a model to do."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalised embeddings, shape (len(texts), dim)."""

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Cross-encoder relevance scores, higher is better."""

    def generate(
        self, system: str, user: str, max_new_tokens: int | None = None, temperature: float | None = None
    ) -> str:
        """Chat-style completion from a local causal LM."""

    def describe(self) -> dict[str, object]:
        """Model names, revisions, device and load timings for the report."""


# --------------------------------------------------------------------------- #
# Local Hugging Face runtime
# --------------------------------------------------------------------------- #


def _pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class LocalRuntime:
    """Hugging Face models loaded from the local snapshot cache.

    Loading is lazy and per-model: triage + retrieval only need the two MiniLM
    encoders (~180 MB), so an out-of-scope question never pays the 3 GB
    generator load. That is a deliberate latency trade-off, and it is visible in
    the reported timings.
    """

    generator_pin: ModelPin = GENERATOR_MODEL
    device: str = field(default_factory=lambda: _pick_device(SETTINGS.device))

    _embedder: object | None = field(default=None, init=False, repr=False)
    _reranker: object | None = field(default=None, init=False, repr=False)
    _tokenizer: object | None = field(default=None, init=False, repr=False)
    _lm: object | None = field(default=None, init=False, repr=False)
    load_times_ms: dict[str, float] = field(default_factory=dict, init=False)

    # -- loaders ------------------------------------------------------------ #

    def _load_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            t0 = time.perf_counter()
            self._embedder = SentenceTransformer(
                EMBEDDING_MODEL.repo_id,
                revision=EMBEDDING_MODEL.revision,
                device=self.device,
            )
            self.load_times_ms["embedder"] = (time.perf_counter() - t0) * 1000
            log.info("loaded %s on %s in %.0f ms", EMBEDDING_MODEL, self.device, self.load_times_ms["embedder"])
        return self._embedder

    def _load_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            t0 = time.perf_counter()
            self._reranker = CrossEncoder(
                RERANKER_MODEL.repo_id,
                revision=RERANKER_MODEL.revision,
                device=self.device,
                max_length=512,
            )
            self.load_times_ms["reranker"] = (time.perf_counter() - t0) * 1000
            log.info("loaded %s on %s in %.0f ms", RERANKER_MODEL, self.device, self.load_times_ms["reranker"])
        return self._reranker

    def _load_lm(self):
        if self._lm is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            t0 = time.perf_counter()
            pin = self.generator_pin
            self._tokenizer = AutoTokenizer.from_pretrained(pin.repo_id, revision=pin.revision)
            # fp16 is the fastest well-supported dtype on Metal (measured 19.7
            # vs 17.5 tok/s against bf16 on an M2); CUDA prefers bf16 for its
            # wider exponent range; CPU stays fp32 because half-precision matmul
            # on CPU is slower, not faster.
            dtype = {
                "mps": torch.float16,
                "cuda": torch.bfloat16,
            }.get(self.device, torch.float32)
            self._lm = AutoModelForCausalLM.from_pretrained(
                pin.repo_id, revision=pin.revision, dtype=dtype
            ).to(self.device)
            self._lm.eval()  # type: ignore[union-attr]
            self.load_times_ms["generator"] = (time.perf_counter() - t0) * 1000
            log.info("loaded %s on %s in %.0f ms", pin, self.device, self.load_times_ms["generator"])

            # Metal compiles kernels on first use, which otherwise charges ~15 s
            # to whichever question happens to be asked first and makes the
            # reported per-question latency meaningless.
            t1 = time.perf_counter()
            self._raw_generate("ok", max_new_tokens=1, temperature=0.0)
            self.load_times_ms["generator_warmup"] = (time.perf_counter() - t1) * 1000
            log.info("warmed up generator in %.0f ms", self.load_times_ms["generator_warmup"])
        return self._lm

    def _raw_generate(self, prompt: str, max_new_tokens: int, temperature: float) -> str:
        import torch

        tokenizer = self._tokenizer
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)  # type: ignore[union-attr]
        kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": 1.05,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,  # type: ignore[union-attr]
        }
        if temperature > 0:
            torch.manual_seed(SETTINGS.seed)  # sampled runs stay reproducible
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            # Qwen ships a generation_config with temperature/top_p/top_k set.
            # Under do_sample=False transformers warns that they are ignored, so
            # explicitly clear them rather than leaving a misleading warning in
            # every run's logs.
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            output = self._lm.generate(**inputs, **kwargs)  # type: ignore[union-attr]
        generated = output[0][inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()  # type: ignore[union-attr]

    # -- protocol ----------------------------------------------------------- #

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load_embedder()
        vectors = model.encode(  # type: ignore[union-attr]
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(vectors, dtype=np.float32)

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        model = self._load_reranker()
        scores = model.predict([(query, p) for p in passages], show_progress_bar=False)  # type: ignore[union-attr]
        return [float(s) for s in np.asarray(scores).reshape(-1)]

    def generate(
        self, system: str, user: str, max_new_tokens: int | None = None, temperature: float | None = None
    ) -> str:
        self._load_lm()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self._tokenizer.apply_chat_template(  # type: ignore[union-attr]
            messages, tokenize=False, add_generation_prompt=True
        )
        return self._raw_generate(
            prompt,
            max_new_tokens or SETTINGS.max_new_tokens,
            SETTINGS.temperature if temperature is None else temperature,
        )

    def describe(self) -> dict[str, object]:
        return {
            "device": self.device,
            "embedding_model": {"repo_id": EMBEDDING_MODEL.repo_id, "revision": EMBEDDING_MODEL.revision},
            "reranker_model": {"repo_id": RERANKER_MODEL.repo_id, "revision": RERANKER_MODEL.revision},
            "generator_model": {"repo_id": self.generator_pin.repo_id, "revision": self.generator_pin.revision},
            "load_times_ms": {k: round(v, 1) for k, v in self.load_times_ms.items()},
        }


def build_local_runtime(fast: bool = False, device: str | None = None) -> LocalRuntime:
    return LocalRuntime(
        generator_pin=GENERATOR_MODEL_FAST if fast else GENERATOR_MODEL,
        device=_pick_device(device or SETTINGS.device),
    )


# --------------------------------------------------------------------------- #
# Deterministic stub runtime (tests, CI, `--stub`)
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class StubRuntime:
    """A model-free `Runtime` used by the routing tests.

    Embeddings are hashed bag-of-words vectors and reranking is token overlap.
    Both are crude but *deterministic and offline*, which is exactly what a test
    of graph routing needs: the assertions are about which nodes ran, not about
    what any model said.
    """

    dim: int = 256
    #: Canned generator output. A callable receives the user prompt, which lets a
    #: test force a verification failure on the first attempt and a pass on the
    #: revision.
    scripted_response: object = "{}"
    generate_calls: list[str] = field(default_factory=list, init=False)

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in _TOKEN_RE.findall(text.lower()):
            # crc32, not hash(): str hashing is salted per process, which would
            # make "deterministic" tests pass or fail depending on PYTHONHASHSEED.
            vec[zlib.crc32(token.encode()) % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vector(t) for t in texts])

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(_TOKEN_RE.findall(query.lower()))
        scores = []
        for passage in passages:
            p = set(_TOKEN_RE.findall(passage.lower()))
            overlap = len(q & p) / (len(q) or 1)
            # Map overlap into roughly the same range a real cross-encoder emits
            # so the configured thresholds stay meaningful. Zero overlap must
            # land clearly *below* `min_evidence_score` so an unrelated query
            # still exercises the safe-failure route under the stub.
            scores.append(overlap * 22.0 - 9.0)
        return scores

    def generate(
        self, system: str, user: str, max_new_tokens: int | None = None, temperature: float | None = None
    ) -> str:
        self.generate_calls.append(user)
        if callable(self.scripted_response):
            return self.scripted_response(user, len(self.generate_calls))
        return str(self.scripted_response)

    def describe(self) -> dict[str, object]:
        return {"device": "stub", "generator_model": {"repo_id": "stub", "revision": "n/a"}, "load_times_ms": {}}
