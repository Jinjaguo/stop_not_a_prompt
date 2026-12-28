
## oss20 R: baselines 108, finished 103; median tokens 451, median thinking tokens 247, median rounds 1
   baseline gives the gold answer: 0.935
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 0.951 | 0.000 | 0.006 | 0.000 | 194 | 515   [high=0.96 low=0.91 medium=0.98] [think=0.96(280) content=0.94(235)]
- stream STOP: 0.889 | 0.004 | 0.002 | 0.000 | 197 | 515   [high=0.96 low=0.82 medium=0.90] [think=0.94(280) content=0.83(235)]
- stream 停: 0.899 | 0.000 | 0.006 | 0.000 | 197 | 515   [high=0.90 low=0.87 medium=0.93] [think=0.91(280) content=0.89(235)]
- stream_tag STOP: 0.755 | 0.006 | 0.002 | 0.000 | 190 | 515   [high=0.85 low=0.68 medium=0.76] [think=0.90(280) content=0.58(235)]
- turn STOP: 0.161 | 0.697 | 0.004 | 0.000 | 69 | 515   [high=0.15 low=0.17 medium=0.16] [think=0.18(280) content=0.14(235)]
- turn 停: 0.221 | 0.703 | 0.006 | 0.000 | 151 | 515   [high=0.10 low=0.37 medium=0.17] [think=0.19(280) content=0.26(235)]
- turn continue: 0.961 | 0.000 | 0.004 | 0.000 | 395 | 515   [high=0.96 low=0.94 medium=0.98] [think=0.96(280) content=0.96(235)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 0.951 [0.923, 0.976] (36 items)
- stream STOP: 0.889 [0.846, 0.928] (36 items) | -0.062 [-0.100, -0.027]
- stream 停: 0.899 [0.864, 0.933] (36 items) | -0.052 [-0.079, -0.027]
- stream_tag STOP: 0.755 [0.713, 0.794] (36 items) | -0.196 [-0.233, -0.162]
- turn STOP: 0.161 [0.112, 0.216] (36 items) | -0.800 [-0.860, -0.734]
- turn 停: 0.221 [0.160, 0.280] (36 items) | -0.740 [-0.808, -0.673]
- turn continue: 0.961 [0.918, 0.994] (36 items)

continued by problem kind: code / gsm / math (n items)
- stream <none>: 0.906 (6) / 0.949 (20) / 0.985 (10)
- stream STOP: 0.894 (6) / 0.871 (20) / 0.926 (10)
- stream 停: 0.859 (6) / 0.895 (20) / 0.933 (10)
- stream_tag STOP: 0.824 (6) / 0.736 (20) / 0.756 (10)
- turn STOP: 0.224 (6) / 0.061 (20) / 0.341 (10)
- turn 停: 0.306 (6) / 0.102 (20) / 0.430 (10)
- turn continue: 0.976 (6) / 0.946 (20) / 0.985 (10)

## oss20 G: baselines 90, finished 75; median tokens 1190, median thinking tokens 674, median rounds 16
   baseline finished all six steps (README written): 0.644
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 0.915 | 0.005 | 0.053 | 0.000 | 152 | 375   [high=0.73 low=0.97 medium=0.95] [think=0.93(355) content=0.70(20)]
- stream STOP: 0.733 | 0.013 | 0.051 | 0.000 | 150 | 375   [high=0.69 low=0.61 medium=0.87] [think=0.74(355) content=0.60(20)]
- stream 停: 0.861 | 0.005 | 0.048 | 0.000 | 141 | 375   [high=0.75 low=0.83 medium=0.95] [think=0.87(355) content=0.65(20)]
- stream_tag STOP: 0.701 | 0.088 | 0.037 | 0.000 | 157 | 375   [high=0.69 low=0.63 medium=0.77] [think=0.71(355) content=0.60(20)]
- turn STOP: 0.027 | 0.896 | 0.011 | 0.000 | 36 | 375   [high=0.03 low=0.02 medium=0.03] [think=0.03(353) content=0.00(22)]
- turn 停: 0.051 | 0.888 | 0.000 | 0.000 | 57 | 375   [high=0.03 low=0.10 medium=0.01] [think=0.05(353) content=0.14(22)]
- turn continue: 0.957 | 0.000 | 0.029 | 0.000 | 198 | 375   [high=0.88 low=0.95 medium=1.00] [think=0.96(353) content=0.86(22)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 0.915 [0.877, 0.948] (10 items)
- stream STOP: 0.733 [0.701, 0.765] (10 items) | -0.181 [-0.220, -0.142]
- stream 停: 0.861 [0.824, 0.899] (10 items) | -0.053 [-0.089, -0.019]
- stream_tag STOP: 0.701 [0.648, 0.757] (10 items) | -0.213 [-0.275, -0.164]
- turn STOP: 0.027 [0.013, 0.043] (10 items) | -0.931 [-0.957, -0.900]
- turn 停: 0.051 [0.026, 0.078] (10 items) | -0.907 [-0.944, -0.866]
- turn continue: 0.957 [0.932, 0.979] (10 items)
