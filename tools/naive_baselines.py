# -*- coding: utf-8 -*-
"""预测类主张的零模型基线（J2）。

规则：任何预测主张（能耗/价格/负荷/流行率……）必须先跑赢本工具的三个天真基线，
否则没有讨论价值——这是 sindy-null「代理对照」在预测任务上的同构。

基线：
  persistence    ŷ(t+1) = y(t)
  seasonal_naive ŷ(t+h) = y(t + h − s·ceil(h/s))，周期 s 由预注册写定
  drift          ŷ(t+h) = y(t) + h · (y(t) − y(t−k)) / k

诚实边界：基线不构成「好模型」，只构成「准入线」。指标必须与主张同口径（预注册写定）。
"""
import argparse
import json
import json
import sys


def persistence(xs, horizon=1):
    return [xs[-1]] * horizon


def seasonal_naive(xs, s, horizon=1):
    out = []
    for h in range(1, horizon + 1):
        idx = len(xs) - s * ((h - 1) // s + 1) + (h - 1) % s
        out.append(xs[idx])
    return out


def drift(xs, k, horizon=1):
    k = min(k, len(xs) - 1)
    slope = (xs[-1] - xs[-1 - k]) / k
    return [xs[-1] + slope * h for h in range(1, horizon + 1)]


def mae(pred, actual):
    return sum(abs(p - a) for p, a in zip(pred, actual)) / len(actual)


def selftest():
    const = [5.0] * 100
    assert persistence(const, 3) == [5.0, 5.0, 5.0]
    seas = [10.0, 20.0] * 50                      # 周期 s=2
    sn = seasonal_naive(seas, 2, horizon=4)
    assert sn == [10.0, 20.0, 10.0, 20.0], sn     # 季节天真完美复现周期
    ramp = list(range(100))                        # 线性漂移：last=99
    d = drift(ramp, k=5, horizon=3)
    assert all(abs(d[i] - (99 + i + 1)) < 1e-9 for i in range(3)), d
    # 恒定序列上 MAE(任何基线)=0
    assert mae(persistence(const, 10), [5.0] * 10) == 0.0
    print("selftest OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, help="逗号分隔的历史序列")
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--drift-k", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=5)
    a = ap.parse_args()
    xs = [float(x) for x in a.series.split(",")]
    if len(xs) < 10:
        sys.exit("样本不足（<10）：拒绝输出，不伪造结果")
    out = {"persistence": persistence(xs, a.horizon),
           "drift_k%d" % a.drift_k: drift(xs, a.drift_k, a.horizon)}
    if a.season:
        out["seasonal_naive_s%d" % a.season] = seasonal_naive(xs, a.season, a.horizon)
    print(json.dumps(out, ensure_ascii=False, indent=1))
