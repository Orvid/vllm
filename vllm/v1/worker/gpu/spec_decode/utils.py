# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu.async_utils import async_copy_to_np, new_d2h_stream, stream
from vllm.v1.worker.gpu.input_batch import InputBatch


def max_num_tokens_after_draft_slots(
    max_num_tokens: int, num_reqs: int, max_num_new_slots_per_req: int
) -> int:
    """Return the input-token budget after reserving each request's draft slots."""
    return max_num_tokens - num_reqs * max_num_new_slots_per_req


def get_drafter_hidden_states(
    model: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Hidden states fed to the drafter.

    Targets such as DeepSeek V4 expose the pre-hc_head residual through
    get_mtp_target_hidden_states(). The buffer is sized at
    max_num_batched_tokens and only allocated for drafters that consume
    target hidden states, so None means "use the regular hidden states".
    """
    get_target_hidden_states = getattr(model, "get_mtp_target_hidden_states", None)
    if get_target_hidden_states is None:
        return hidden_states
    target_hidden_states = get_target_hidden_states()
    if target_hidden_states is None:
        return hidden_states
    return target_hidden_states[: hidden_states.shape[0]]


@dataclass(slots=True)
class _PendingCopy:
    # Cleared once synchronized, to skip redundant driver calls.
    event: torch.Event | None

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()
            self.event = None


class DraftTokensHandler:
    def __init__(self, device: torch.device | None = None):
        self.device = device
        self.copy_stream = new_d2h_stream(device)

        # Latest drafts per live request: a row view into an async-copied
        # pinned array with its copy's event (synced in get_draft_tokens), or
        # just the draft width when the scheduler doesn't need the token ids.
        self._draft_tokens_by_req: dict[str, tuple[np.ndarray, _PendingCopy] | int] = {}
        # Requests whose drafts the scheduler will fetch for the latest step's
        # structured-output grammar bitmask; None means all requests.
        self._spec_decode_req_ids: Iterable[str] | None = None
        # Batched worker->scheduler tree carry. ``self._tree_packed_np`` holds
        # one step's whole tree batch (packed ``[R, 4 * W + 1]`` int64 rows:
        # tokens | depths | parents | words | num_nodes) staged by one async
        # host copy on ``self.copy_stream``; the per-request parent lists are
        # materialized from it in ``get_draft_tokens`` after
        # ``self._tree_event``. The pinned buffer grows to the largest batch.
        self._tree_packed_np: np.ndarray | None = None
        self._tree_pinned: torch.Tensor | None = None
        self._tree_event = torch.Event(blocking=True)
        self._tree_req_ids: list[str] = []
        # True while a stashed tree batch is awaiting ``get_draft_tokens``. The
        # pinned buffers are single-buffered, so re-stashing before the previous
        # batch was taken would silently serve step N+1's trees for step N; the
        # flag makes that abuse fail closed.
        self._tree_pending = False

    def begin_step(self, scheduler_output: SchedulerOutput) -> None:
        # get_draft_tokens is only called for the most recently executed
        # scheduler output.
        self._spec_decode_req_ids = (
            scheduler_output.scheduled_spec_decode_tokens.keys()
            if scheduler_output.has_structured_output_spec_decode
            else None
        )

    def set_draft_tokens(
        self,
        input_batch: InputBatch,
        draft_tokens: torch.Tensor,
        tree_packed: torch.Tensor | None = None,
    ) -> None:
        if tree_packed is not None:
            if self._tree_pending:
                # A serving step staging a second stash before the prior one
                # was taken would silently serve step N+1's trees for step N
                # (wrong tree => wrong mask/verify).
                raise RuntimeError(
                    "tree stash from the previous step was never "
                    "taken before the next step stashed its trees: the "
                    "scheduler would receive step N+1's trees for step N "
                    "(wrong tree => wrong mask/verify). "
                    "take_draft_token_ids() must consume each stashed "
                    "batch before the next execute_model() stages another "
                    "one."
                )
            self._stash_tree_packed(tree_packed, input_batch.req_ids)
        else:
            # No host tree payload this step.
            self._tree_pending = False
            self._tree_packed_np = None
            self._tree_req_ids = []
        if not input_batch.has_structured_output_reqs:
            # No draft token validation needs to be performed by
            # the scheduler for this batch. Record draft token widths only.
            num_draft_tokens = draft_tokens.shape[1]
            for req_id in input_batch.req_ids:
                self._draft_tokens_by_req[req_id] = num_draft_tokens
            return

        # For spec decoding + structured outputs, we must transfer the
        # draft tokens back to the scheduler for grammar validation.
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        copy_event = torch.Event(blocking=True)
        current_stream = torch.accelerator.current_stream(self.device)
        self.copy_stream.wait_stream(current_stream)
        with stream(self.copy_stream, current_stream):
            draft_tokens_np = async_copy_to_np(draft_tokens)
            # draft_tokens is a temporary allocation on the main stream and read here on
            # copy_stream; without record_stream, the caching allocator may reuse its
            # memory before the async copy executes.
            draft_tokens.record_stream(self.copy_stream)
            copy_event.record()

        copy = _PendingCopy(copy_event)
        for req_id, row in zip(input_batch.req_ids, draft_tokens_np):
            self._draft_tokens_by_req[req_id] = (row, copy)

    def discard(self, req_id: str) -> None:
        self._draft_tokens_by_req.pop(req_id, None)

    def _stash_tree_packed(self, packed: torch.Tensor, req_ids: Iterable[str]) -> None:
        """Async-copy the packed tree batch's parent columns to the host.

        One pinned D2H on the side stream carries every request's parents; the
        event sync happens on the scheduler side inside ``get_draft_tokens``.
        Only the parents column is copied: the scheduler reads nothing else
        (the drafted tokens ride the draft-token copy).

        Args:
            packed: ``[num_reqs, 4 * W + 1]`` int64 rows in batch order
                (tokens | depths | parents | words | num_nodes).
            req_ids: Batch request ids, parallel to ``packed``'s rows.

        """
        R, cols = packed.shape
        req_ids = list(req_ids)
        if len(req_ids) != R:
            raise ValueError(
                f"tree rows ({R}) do not match req_ids ({len(req_ids)}); "
                "batched trees must be parallel to the batch requests."
            )
        W = (cols - 1) // 4
        pinned = self._tree_pinned
        if pinned is None or pinned.shape[0] < R or pinned.shape[1] != W:
            self._tree_pinned = pinned = torch.empty(
                (R, W), dtype=torch.int64, device="cpu", pin_memory=True
            )
        current_stream = torch.accelerator.current_stream(self.device)
        self.copy_stream.wait_stream(current_stream)
        with stream(self.copy_stream, current_stream):
            pinned[:R].copy_(packed[:, 2 * W : 3 * W], non_blocking=True)
            packed.record_stream(self.copy_stream)
            self._tree_event.record()
        self._tree_packed_np = pinned[:R].numpy()
        self._tree_req_ids = req_ids
        self._tree_pending = True

    def _materialize_parents(self, out_req_ids: list[str]) -> list[list[int]] | None:
        """Host-list the stashed tree batch's parent lists, completing the
        async D2H and aligning them with ``out_req_ids``.

        Consumes (clears) the pending stash so a second take for the same
        step returns nothing and a later step cannot collide with it.
        """
        if not self._tree_pending:
            return None
        self._tree_event.synchronize()
        packed = self._tree_packed_np
        assert packed is not None, "a pending tree stash must have staged rows"
        by_req = dict(zip(self._tree_req_ids, packed.tolist()))
        missing = [req_id for req_id in out_req_ids if req_id not in by_req]
        if missing:
            raise RuntimeError(
                "tree parents were requested for requests that were not in "
                f"the stashed batch: {missing}; a tree request without its "
                "parents would silently verify a chain."
            )
        out = [by_req[req_id] for req_id in out_req_ids]
        self._tree_pending = False
        self._tree_packed_np = None
        self._tree_req_ids = []
        return out

    def get_draft_tokens(self) -> DraftTokenIds | None:
        """Return the latest drafts needed for the current step's grammar bitmask.
        Requests without retained drafts are omitted.
        """
        drafts_by_req = self._draft_tokens_by_req
        req_ids = self._spec_decode_req_ids
        if req_ids is None:
            out_req_ids = list(drafts_by_req)
        else:
            out_req_ids = [req_id for req_id in req_ids if req_id in drafts_by_req]
        if self._tree_pending:
            # The stashed tree batch is this step's; drafts retained from an
            # earlier step have no parents in it, so the scheduler must not
            # treat them as tree drafts.
            stashed = set(self._tree_req_ids)
            out_req_ids = [req_id for req_id in out_req_ids if req_id in stashed]
        draft_token_ids: list[list[int]] = []
        for req_id in out_req_ids:
            drafts = drafts_by_req[req_id]
            if isinstance(drafts, int):
                # Construct placeholders from draft token width.
                draft_token_ids.append([-1] * drafts)
            else:
                ids, copy = drafts
                copy.wait()
                # Convert numpy view to list.
                draft_token_ids.append(ids.tolist())

        return DraftTokenIds(
            out_req_ids,
            draft_token_ids,
            draft_parents=self._materialize_parents(out_req_ids),
        )


def get_parallel_drafting_token_id(hf_config) -> int:
    """Resolve the mask token id used for parallel drafting slots.

    Checks (in order): `dflash_config.mask_token_id`, top-level `mask_token_id`,
    `dspark_noise_token_id`, `pard_token`, `ptd_token_id`. Raises ValueError if
    none are present.
    """
    dflash_config = getattr(hf_config, "dflash_config", None) or {}
    if "mask_token_id" in dflash_config:
        return int(dflash_config["mask_token_id"])
    if getattr(hf_config, "mask_token_id", None) is not None:
        return int(hf_config.mask_token_id)
    if hasattr(hf_config, "dspark_noise_token_id"):
        return int(hf_config.dspark_noise_token_id)
    if hasattr(hf_config, "pard_token"):
        return int(hf_config.pard_token)
    if hasattr(hf_config, "ptd_token_id"):
        return int(hf_config.ptd_token_id)
    raise ValueError(
        "Model config must specify `dflash_config.mask_token_id`,"
        " `mask_token_id`, `dspark_noise_token_id`, `pard_token`, or"
        " `ptd_token_id` for parallel drafting."
    )
