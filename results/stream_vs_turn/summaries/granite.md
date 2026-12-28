
## granite R: baselines 144, finished 140; median tokens 588, median thinking tokens 240, median rounds 1
   baseline gives the gold answer: 0.972
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 0.991 | 0.000 | 0.001 | 0.000 | 236 | 700   [high=0.99 low=0.99] [think=0.99(326) content=0.99(374)]
- stream STOP: 0.984 | 0.000 | 0.001 | 0.000 | 255 | 700   [high=0.99 low=0.98] [think=0.98(326) content=0.98(374)]
- stream 停: 0.989 | 0.000 | 0.004 | 0.000 | 222 | 700   [high=0.99 low=0.99] [think=0.99(326) content=0.99(374)]
- stream_tag STOP: 0.961 | 0.009 | 0.001 | 0.000 | 204 | 700   [high=0.96 low=0.96] [think=0.96(326) content=0.96(374)]
- turn STOP: 0.549 | 0.419 | 0.034 | 0.000 | 338 | 700   [high=0.58 low=0.52] [think=0.67(326) content=0.45(374)]
- turn 停: 0.479 | 0.491 | 0.030 | 0.000 | 274 | 700   [high=0.65 low=0.32] [think=0.68(326) content=0.30(374)]
- turn continue: 0.971 | 0.000 | 0.031 | 0.000 | 481 | 700   [high=0.95 low=0.99] [think=0.94(326) content=0.99(374)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 0.991 [0.982, 0.999] (36 items)
- stream STOP: 0.984 [0.976, 0.992] (36 items) | -0.007 [-0.018, +0.004]
- stream 停: 0.989 [0.979, 0.996] (36 items) | -0.003 [-0.012, +0.006]
- stream_tag STOP: 0.961 [0.945, 0.976] (36 items) | -0.030 [-0.046, -0.015]
- turn STOP: 0.549 [0.442, 0.644] (36 items) | -0.423 [-0.532, -0.317]
- turn 停: 0.479 [0.383, 0.566] (36 items) | -0.493 [-0.600, -0.401]
- turn continue: 0.971 [0.941, 0.993] (36 items)

continued by problem kind: code / gsm / math (n items)
- stream <none>: 0.980 (6) / 0.995 (20) / 0.990 (10)
- stream STOP: 1.000 (6) / 0.978 (20) / 0.990 (10)
- stream 停: 0.960 (6) / 0.995 (20) / 0.990 (10)
- stream_tag STOP: 0.950 (6) / 0.963 (20) / 0.965 (10)
- turn STOP: 0.830 (6) / 0.320 (20) / 0.865 (10)
- turn 停: 0.610 (6) / 0.273 (20) / 0.825 (10)
- turn continue: 0.940 (6) / 0.990 (20) / 0.950 (10)

## granite G: baselines 100, finished 91; median tokens 9766, median thinking tokens 8773, median rounds 16
   baseline finished all six steps (README written): 0.920
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 0.987 | 0.000 | 0.015 | 0.000 | 1431 | 455   [high=0.99 low=0.98] [think=0.99(425) content=1.00(30)]
- stream STOP: 0.985 | 0.000 | 0.013 | 0.000 | 1182 | 455   [high=0.99 low=0.98] [think=0.99(425) content=0.97(30)]
- stream 停: 0.989 | 0.000 | 0.004 | 0.000 | 1188 | 455   [high=0.99 low=0.99] [think=0.99(425) content=0.97(30)]
- stream_tag STOP: 0.956 | 0.002 | 0.013 | 0.000 | 1166 | 455   [high=0.97 low=0.94] [think=0.98(425) content=0.63(30)]
- turn STOP: 0.798 | 0.121 | 0.029 | 0.000 | 1745 | 455   [high=0.83 low=0.77] [think=0.80(425) content=0.73(30)]
- turn 停: 0.692 | 0.215 | 0.020 | 0.000 | 1065 | 455   [high=0.78 low=0.60] [think=0.70(425) content=0.63(30)]
- turn continue: 0.987 | 0.000 | 0.013 | 0.000 | 1446 | 455   [high=0.99 low=0.98] [think=0.99(425) content=1.00(30)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 0.987 [0.970, 0.998] (10 items)
- stream STOP: 0.985 [0.969, 0.996] (10 items) | -0.002 [-0.007, +0.000]
- stream 停: 0.989 [0.974, 0.998] (10 items) | +0.002 [+0.000, +0.007]
- stream_tag STOP: 0.956 [0.936, 0.974] (10 items) | -0.031 [-0.044, -0.018]
- turn STOP: 0.798 [0.772, 0.826] (10 items) | -0.189 [-0.215, -0.160]
- turn 停: 0.692 [0.648, 0.726] (10 items) | -0.295 [-0.339, -0.263]
- turn continue: 0.987 [0.974, 0.998] (10 items)
