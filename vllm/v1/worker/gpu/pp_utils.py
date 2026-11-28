# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

PP_POSITIONS_KEY = "pp_positions"


@dataclass(slots=True)
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event

    sampled_tokens: torch.Tensor  # [num_reqs, sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]
    draft_tokens: torch.Tensor | None = None  # [num_reqs, num_speculative_steps]
    # Tree verification: the trees drafted for the next step (packed rows),
    # and the step's verified trees, accepted arenas and anchor positions,
    # which this stage's KV compaction needs.
    tree_packed: torch.Tensor | None = None  # [num_reqs, packed width]
    accepted_arenas: torch.Tensor | None = None  # [num_reqs, 1 + W]
    tree_batch: Any = None
    tree_anchors: torch.Tensor | None = None  # [num_reqs]
    # Verify width the last stage chose for each request's next step (host,
    # pinned; landed once ``event`` has).
    tree_widths: torch.Tensor | None = None  # [num_reqs]


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if input_batch.max_seq_len_np is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    Uses a dedicated NCCL communicator (sibling of the PP `device_group`)
    for the broadcast so it does not serialize on the wire with the
    inter-stage hidden-state p2p send/recv ops.
    """

    def __init__(
        self,
        max_num_reqs: int,
        num_speculative_steps: int,
        device: torch.device,
        num_draft_tokens: int | None = None,
        tree_packed_width: int = 0,
        tree_arena_width: int = 0,
    ):
        """Args:
        max_num_reqs: Most requests in a step.
        num_speculative_steps: Draft positions per step.
        device: This rank's device.
        num_draft_tokens: Draft tokens carried per request, when it
            differs from ``num_speculative_steps`` (tree width).
        tree_packed_width: Width of a packed drafted tree (0 = no trees).
        tree_arena_width: Columns of the tree verifier's accepted arenas.

        """
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.num_speculative_steps = num_speculative_steps
        self.num_draft_tokens = (
            num_speculative_steps if num_draft_tokens is None else num_draft_tokens
        )
        self.tree_packed_width = tree_packed_width
        self.tree_arena_width = tree_arena_width
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        # Dedicated subgroup for the sampled-token broadcast.
        self.broadcast_group = get_pp_group().make_sibling_device_group(
            group_desc="pp_broadcast"
        )
        # Whether sampled tokens were broadcast this step.
        self.sampled_tokens_broadcast = False
        # Aux hidden states taken by earlier stages, and by this non-last stage.
        self.upstream_aux_keys: tuple[str, ...] = ()
        self.local_aux_keys: tuple[str, ...] = ()
        self.num_aux_hidden_states = 0
        # Whether positions depend on encoder outputs, which only the first
        # stage has, so later stages use the first stage's positions.
        self.relay_positions = False

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def _sample_len(self, input_batch: InputBatch) -> int:
        # Width of the sampled-token broadcast. Must be the same on all ranks.
        return self.max_sample_len if input_batch.num_draft_tokens > 0 else 1

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.models.interfaces import get_eagle_decoder

        decoder = get_eagle_decoder(model)
        assert decoder is not None
        self.upstream_aux_keys, self.local_aux_keys = (
            decoder.aux_hidden_state_slot_keys()
        )
        self.num_aux_hidden_states = len(decoder.aux_hidden_state_layers)

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Forward earlier stages' aux hidden states next to this stage's."""
        missing = [
            key
            for key in self.local_aux_keys
            if key not in output_intermediate_tensors.tensors
        ]
        if missing:
            raise RuntimeError(
                f"The model did not send aux hidden states {missing} to the next "
                "PP stage; its forward must add pack_local_aux_hidden_states() "
                "to the IntermediateTensors it returns."
            )
        if not self.upstream_aux_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {key: intermediate_tensors[key] for key in self.upstream_aux_keys}
        )

    def add_positions_buffer(
        self,
        intermediate_tensors: IntermediateTensors,
        max_num_tokens: int,
        num_dims: int,
    ) -> None:
        """Add the relayed positions to the persistent intermediate tensors,
        which every PP transport checks received tensors against."""
        if not self.relay_positions:
            return
        intermediate_tensors[PP_POSITIONS_KEY] = torch.zeros(
            (max_num_tokens, num_dims), dtype=torch.int64, device=self.device
        )

    def send_positions(
        self, output_intermediate_tensors: IntermediateTensors, positions: torch.Tensor
    ) -> IntermediateTensors:
        """Add this step's positions to the tensors sent to the next stage."""
        if not self.relay_positions:
            return output_intermediate_tensors
        # Token-major, since IntermediateTensors are sliced along dim 0.
        token_major = positions.movedim(-1, 0).contiguous()
        return IntermediateTensors(
            output_intermediate_tensors.tensors | {PP_POSITIONS_KEY: token_major}
        )

    def receive_positions(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Overwrite the locally prepared positions with the first stage's."""
        if not self.relay_positions:
            return
        received = intermediate_tensors[PP_POSITIONS_KEY][:num_tokens]
        positions[..., :num_tokens].copy_(received.movedim(0, -1))

    def add_upstream_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        model_output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Turn the last stage's model output, which carries only the aux hidden
        states this stage took, into the full list the speculator reads. Call it
        once per forward."""
        if isinstance(model_output, tuple):
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states, aux_hidden_states = model_output, []
        if self.upstream_aux_keys:
            assert intermediate_tensors is not None
            aux_hidden_states = [
                intermediate_tensors[key] for key in self.upstream_aux_keys
            ] + aux_hidden_states
        if len(aux_hidden_states) != self.num_aux_hidden_states:
            raise RuntimeError(
                f"The last PP stage has {len(aux_hidden_states)} aux hidden states "
                f"for {self.num_aux_hidden_states} requested layers; the model's "
                "forward must take them at global layer indices."
            )
        return hidden_states, aux_hidden_states

    def get_prev_sampled_outputs(
        self, draft_tokens_to_update: torch.Tensor | None = None
    ) -> dict[str, Any] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`.
        """
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)

        self.main_stream.wait_event(slot.event)
        if slot.draft_tokens is not None and draft_tokens_to_update is not None:
            draft_tokens = slot.draft_tokens
            draft_idx_mapping = slot.idx_mapping
            if exclude_mask.any():
                keep = ~exclude_mask
                keep_t = torch.as_tensor(keep, device=self.device)
                draft_tokens = draft_tokens[keep_t]
                draft_idx_mapping = async_tensor_h2d(
                    slot.idx_mapping_np[keep], device=self.device
                )
            draft_tokens_to_update[draft_idx_mapping] = draft_tokens

        outputs: dict[str, Any] = dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
            draft_tokens=slot.draft_tokens,
        )
        if slot.tree_packed is not None or slot.accepted_arenas is not None:
            tree_widths = None
            if slot.tree_widths is not None:
                # The broadcast landed long ago (this slot is pp_size steps
                # old); wait for its host copy only.
                slot.event.synchronize()
                tree_widths = slot.tree_widths.numpy()
            outputs["tree"] = dict(
                tree_widths=tree_widths,
                keep_np=~exclude_mask,
                idx_mapping=slot.idx_mapping,
                idx_mapping_np=slot.idx_mapping_np,
                num_sampled=slot.num_sampled,
                tree_packed=slot.tree_packed,
                accepted_arenas=slot.accepted_arenas,
                tree_batch=slot.tree_batch,
                tree_anchors=slot.tree_anchors,
            )
        return outputs

    def broadcast_drafts(
        self,
        draft_tokens: torch.Tensor,
        tree_packed: torch.Tensor | None = None,
        tree_widths: np.ndarray | None = None,
    ) -> None:
        """Broadcast draft proposals so non-last ranks can embed real token ids
        (and, for tree verification, build the same trees, verifying each
        request's next step at ``tree_widths``, ``[num_reqs]``)."""
        assert self.is_last_rank
        if self.sampled_tokens_broadcast:
            with torch.cuda.stream(self.broadcast_stream):
                self.broadcast_stream.wait_stream(self.main_stream)
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.broadcast_group
                )
                draft_tokens.record_stream(self.broadcast_stream)
                if self.tree_packed_width:
                    relay = torch.empty(
                        draft_tokens.shape[0],
                        self.tree_packed_width + 1,
                        dtype=torch.int64,
                        device=self.device,
                    )
                    if tree_packed is None:
                        relay[:, : self.tree_packed_width].zero_()
                    else:
                        # A copy: the selector rewrites its buffer next step.
                        relay[:, : self.tree_packed_width].copy_(tree_packed)
                        tree_packed.record_stream(self.broadcast_stream)
                    if tree_widths is None:
                        # 0: the full width (no adaptive width).
                        relay[:, -1].zero_()
                    else:
                        relay[:, -1] = torch.from_numpy(
                            tree_widths.astype(np.int64)
                        ).to(self.device)
                    torch.distributed.broadcast(
                        relay, src=self.last_rank, group=self.broadcast_group
                    )

    def receive(self, input_batch: InputBatch, recv_drafts: bool) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch. `recv_drafts` must match whether the last rank
        calls `broadcast_drafts` for this step."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            # Leave this step's reserved slot as None.
            return False
        verifies_trees = (
            self.tree_arena_width > 0 and input_batch.tree_batch is not None
        )

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        num_reqs = input_batch.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sample_len = self._sample_len(input_batch)
            sampled_tokens = torch.empty(
                num_reqs, sample_len, dtype=torch.int64, device=self.device
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            torch.distributed.broadcast(
                sampled_tokens, src=self.last_rank, group=self.broadcast_group
            )
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            accepted_arenas = None
            tree_anchors = None
            if self.tree_arena_width:
                relay = torch.empty(
                    num_reqs,
                    self.tree_arena_width + 1,
                    dtype=torch.int64,
                    device=self.device,
                )
                torch.distributed.broadcast(
                    relay, src=self.last_rank, group=self.broadcast_group
                )
                accepted_arenas = relay[:, : self.tree_arena_width]
                tree_anchors = relay[:, -1]
            draft_tokens = None
            if recv_drafts:
                draft_tokens = sampled_tokens.new_empty(num_reqs, self.num_draft_tokens)
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.broadcast_group
                )
                if self.tree_packed_width:
                    relay = torch.empty(
                        num_reqs,
                        self.tree_packed_width + 1,
                        dtype=torch.int64,
                        device=self.device,
                    )
                    torch.distributed.broadcast(
                        relay, src=self.last_rank, group=self.broadcast_group
                    )
                    tree_packed = relay[:, : self.tree_packed_width]
                    tree_widths = torch.empty(
                        num_reqs, dtype=torch.int64, pin_memory=True
                    )
                    # Async D2H of the widths column, behind the lane event.
                    tree_widths.copy_(relay[:, -1], non_blocking=True)
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            # Must record_stream since these were allocated on broadcast stream but
            # later used on the main stream.
            for t in (sampled_tokens, combined, accepted_arenas, draft_tokens):
                if t is not None:
                    t.record_stream(self.main_stream)
            if tree_packed is not None:
                tree_packed.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
            draft_tokens,
            tree_packed=tree_packed,
            accepted_arenas=accepted_arenas if verifies_trees else None,
            tree_batch=input_batch.tree_batch if verifies_trees else None,
            tree_anchors=tree_anchors if verifies_trees else None,
            tree_widths=tree_widths,
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
        accepted_arenas: torch.Tensor | None = None,
        tree_anchors: torch.Tensor | None = None,
    ) -> None:
        """Broadcast the step's sampled tokens (and, after a tree verify, the
        accepted arenas, ``[>= num_reqs, 1 + W]``, plus the verify's anchor
        positions, packed as one ``[num_reqs, (1 + W) + 1]`` relay)."""
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            self.sampled_tokens_broadcast = False
            return
        verifies_trees = (
            self.tree_arena_width > 0 and input_batch.tree_batch is not None
        )

        assert sampled_token_ids.dtype == torch.int64
        self.sampled_tokens_broadcast = True

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            # receive() allocates the same width on the other ranks.
            assert sampled_token_ids.shape[-1] == self._sample_len(input_batch)
            torch.distributed.broadcast(
                sampled_token_ids.contiguous(),
                src=self.last_rank,
                group=self.broadcast_group,
            )
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            if self.tree_arena_width:
                # Sent on every step, so every rank runs the same broadcasts
                # whether or not it verified trees this step (-1: none).
                relay = torch.empty(
                    input_batch.num_reqs,
                    self.tree_arena_width + 1,
                    dtype=torch.int64,
                    device=self.device,
                )
                if verifies_trees:
                    assert accepted_arenas is not None
                    assert accepted_arenas.shape[1] == self.tree_arena_width
                    assert tree_anchors is not None
                    assert tree_anchors.shape[0] == input_batch.num_reqs
                    # A copy: the verifier rewrites its buffer next step.
                    relay[:, : self.tree_arena_width].copy_(
                        accepted_arenas[: input_batch.num_reqs]
                    )
                    accepted_arenas.record_stream(self.broadcast_stream)
                    relay[:, -1] = tree_anchors
                    tree_anchors.record_stream(self.broadcast_stream)
                else:
                    relay.fill_(-1)
                torch.distributed.broadcast(
                    relay, src=self.last_rank, group=self.broadcast_group
                )
            for tensor in (sampled_token_ids, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)
