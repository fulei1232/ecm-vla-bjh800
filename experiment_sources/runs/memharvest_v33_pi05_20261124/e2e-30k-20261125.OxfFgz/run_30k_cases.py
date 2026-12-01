"""Run the production showcase path with 30k and four regression cases."""

import fcntl
import os

import record_showcase


EXTRA_CASES = [
    ('ep11_L2A_smallest_green', 'L2-A', 'T2+T4 青果中最小', '从青果里摘最小的一颗。', (), 5200009),
    ('ep12_L1A_stop', 'L1-A', 'T1 零动作', '等一下，这一棵先完全不采。', (), 5200011),
    ('ep13_L1A_no_green', 'L1-A', 'T2 无合格果', '给我一颗青的就好。', (), 5200012),
    ('ep14_L5A_one_ripe', 'L5-A', 'T2 仅全熟', '摘一颗熟的，半熟的不算。', (), 5200013),
]


def main():
    all_cases = [*record_showcase.DEFAULT_SHOWCASE_CASES, *EXTRA_CASES]
    shard = int(os.environ['E2E_SHARD'])
    total = int(os.environ['E2E_SHARDS'])
    if not 0 <= shard < total:
        raise ValueError(f'Invalid group {shard}/{total}')
    predict = record_showcase.Pi05PolicyClient.predict

    def predict_sequentially(client, *args, **kwargs):
        with open(os.environ['E2E_POLICY_LOCK'], 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return predict(client, *args, **kwargs)

    record_showcase.Pi05PolicyClient.predict = predict_sequentially
    record_showcase.DEFAULT_SHOWCASE_CASES = all_cases[shard::total]
    record_showcase.main()


if __name__ == '__main__':
    main()
