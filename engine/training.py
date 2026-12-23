"""Reconstruct exact constrained-policy contexts. No trainer or CUDA dependency."""

import numpy as np
import task


def batches(tape, tokens):
    """Yield one batch of live rows per turn with causal next-token indices.

    For each (row, j), evaluate policy logits at positions[j], restrict the
    vocabulary to support[j], divide by temperature, then take log_softmax.
    The chosen vocabulary ID is actions[row, j]. All other tokens are inputs.
    Use lane indices to assign per-trajectory returns across turn boundaries.
    """
    allowed = [tokens.action[10:14], tokens.action[1:10], tokens.action[:10]]
    for r in range(task.TURNS):
        b = np.flatnonzero(tape["active"][r])
        if not len(b):
            break
        actions = tape["ids"][r, b]
        if r:
            prefix = tape["obs"][r - 1, b]
            sources = tape["next_cues"][r - 1, b]
        else:
            prefix = tape["prompt"][b]
            sources = tape["cues"][b]
        parts = [prefix]
        pos = []
        end = prefix.shape[1]
        for j in range(task.ACTIONS):
            if j % 3 == 0:
                cue = sources[:, j // 3]
                end += cue.shape[1]
                parts.append(cue)
            pos.append(end - 1)
            parts.append(actions[:, j : j + 1])
            end += 1
        sequence = np.concatenate(parts, axis=1)
        pos = np.asarray(pos, np.int32)
        np.testing.assert_array_equal(sequence[:, pos + 1], actions)
        mask = np.zeros_like(sequence, dtype=bool)
        mask[:, pos + 1] = True
        yield dict(
            turn=r,
            lane=b,
            input_ids=sequence,
            loss_mask=mask,
            positions=pos,
            actions=actions,
            support=allowed * 8,
            temperature=task.TEMP,
            behavior_logp=tape["logp"][r, b],
            rewards=tape["reward"][r, b],
            done=(tape["first"][b] == r) | (r == task.TURNS - 1),
        )
