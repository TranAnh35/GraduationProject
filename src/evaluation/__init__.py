"""Evaluation package.

Đường rebuild chỉ dùng `src.evaluation.estimator` (metric dense, evaluator duy nhất) và
`src.evaluation.baselines` (B1/B2/B3). `downstream_benchmarks`, `cscan_extractor` và
`visualizations` đã bị xoá ở G1 cùng trainer cũ; downstream latent chấm qua
`CrossConditionJEPA.extract_features` + Mahalanobis trong driver.
"""
