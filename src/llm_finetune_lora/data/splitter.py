"""数据集切分：基于固定种子的可复现 train / validation / test 划分。"""

from __future__ import annotations

import random

from ..models import DatasetSplit, InstructionPair


def split_dataset(
    pairs: list[InstructionPair],
    eval_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> DatasetSplit:
    """按种子洗牌后切分；保证训练集至少保留 1 条样本。"""
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    if total == 0:
        return DatasetSplit()

    n_test = int(total * test_ratio)
    n_val = int(total * eval_ratio)
    # 训练集至少留 1 条
    while n_test + n_val >= total and (n_test > 0 or n_val > 0):
        if n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1

    test = shuffled[:n_test]
    validation = shuffled[n_test : n_test + n_val]
    train = shuffled[n_test + n_val :]
    return DatasetSplit(train=train, validation=validation, test=test)
