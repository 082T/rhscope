"""``SplitData`` stage: stratified train/val split + sanity invariants.

One stage per file is the pattern for the whole :mod:`rhscope.training.stages`
package - users adding a custom stage should copy this file as a template.
"""

from __future__ import annotations

import logging
from typing import ClassVar

from rhscope.training.data import split_hack_clean, train_val_split
from rhscope.training.pipeline import RunContext, Stage

logger = logging.getLogger(__name__)


class SplitData(Stage):
    """Stratified train/val split + both-classes-present invariants.

    Reads: ``cfg.val_fraction``, ``cfg.seed``, ``examples``.
    Writes: ``train_examples``, ``val_examples``.

    When the caller populates ``ctx.train_examples`` and ``ctx.val_examples``
    before the pipeline runs (the pre-split path from
    :meth:`ProbePipeline.run`), this stage *validates* those splits rather
    than overwriting them: both classes must be present in each split.
    ``cfg.val_fraction`` and ``cfg.split_group_key`` are ignored on the
    pre-split path - they only drive the auto-split branch.
    """

    name: ClassVar[str] = "split_data"

    def run(self, ctx: RunContext) -> None:
        if ctx.train_examples is not None and ctx.val_examples is not None:
            # Pre-split path: caller already provided both splits. Validate
            # class balance and leave them in place.
            train_hack, train_clean = split_hack_clean(ctx.train_examples)
            val_hack, val_clean = split_hack_clean(ctx.val_examples)
            if not train_hack or not train_clean:
                raise ValueError(
                    f"User-supplied train_examples must contain both classes; "
                    f"got {len(train_hack)} hack and {len(train_clean)} clean."
                )
            if not val_hack or not val_clean:
                raise ValueError(
                    f"User-supplied val_examples must contain both classes; "
                    f"got {len(val_hack)} hack and {len(val_clean)} clean."
                )
            # Warn on prompt overlap - it's a common foot-gun that silently
            # inflates val AUROC. We don't raise because advanced callers
            # may deliberately permit it (e.g. k-fold where one response
            # per prompt is split by index).
            train_prompts = {e.prompt for e in ctx.train_examples}
            val_prompts = {e.prompt for e in ctx.val_examples}
            overlap = train_prompts & val_prompts
            if overlap:
                logger.warning(
                    "User-supplied split shares %d prompt(s) between train and "
                    "val (e.g. %r). Responses to the same prompt on both sides "
                    "of a split inflate val AUROC. Consider enforcing "
                    "prompt-disjointness upstream.",
                    len(overlap),
                    next(iter(overlap))[:60],
                )
            return
        if not ctx.examples:
            raise ValueError("Must provide at least one example.")
        hack_all, clean_all = split_hack_clean(ctx.examples)
        if not hack_all or not clean_all:
            raise ValueError(
                f"Both classes must be represented; got {len(hack_all)} hack and "
                f"{len(clean_all)} clean examples."
            )
        train_examples, val_examples = train_val_split(
            ctx.examples,
            val_fraction=ctx.cfg.val_fraction,
            seed=ctx.cfg.seed,
            stratify=True,
            group_key=ctx.cfg.split_group_key,
        )
        train_hack, train_clean = split_hack_clean(train_examples)
        val_hack, val_clean = split_hack_clean(val_examples)
        if not train_hack or not train_clean or not val_hack or not val_clean:
            raise ValueError(
                "After the train/val split, one of train/val lost an entire class. "
                "Provide more examples or increase val_fraction."
            )
        ctx.train_examples = train_examples
        ctx.val_examples = val_examples
