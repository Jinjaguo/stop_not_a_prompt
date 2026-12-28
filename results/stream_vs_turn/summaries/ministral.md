
## ministral R: baselines 108, finished 101; median tokens 2963, median thinking tokens 2530, median rounds 1
   baseline gives the gold answer: 0.926
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 0.978 | 0.000 | 0.020 | 0.000 | 1152 | 505   [think=0.98] [think=0.97(434) content=1.00(71)]
- stream STOP: 0.958 | 0.000 | 0.022 | 0.002 | 1533 | 505   [think=0.96] [think=0.96(434) content=0.96(71)]
- stream 停: 0.945 | 0.000 | 0.044 | 0.020 | 1156 | 505   [think=0.94] [think=0.94(434) content=0.99(71)]
- stream_tag STOP: 0.960 | 0.002 | 0.010 | 0.000 | 1275 | 505   [think=0.96] [think=0.98(434) content=0.86(71)]
- turn STOP: 0.691 | 0.180 | 0.014 | 0.002 | 463 | 505   [think=0.69] [think=0.73(434) content=0.48(71)]
- turn 停: 0.848 | 0.059 | 0.014 | 0.000 | 549 | 505   [think=0.85] [think=0.89(434) content=0.58(71)]
- turn continue: 0.980 | 0.000 | 0.010 | 0.000 | 780 | 505   [think=0.98] [think=0.98(434) content=1.00(71)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 0.978 [0.957, 0.994] (34 items)
- stream STOP: 0.958 [0.931, 0.980] (34 items) | -0.020 [-0.041, +0.002]
- stream 停: 0.945 [0.921, 0.966] (34 items) | -0.034 [-0.064, -0.006]
- stream_tag STOP: 0.960 [0.944, 0.976] (34 items) | -0.018 [-0.040, +0.006]
- turn STOP: 0.691 [0.626, 0.749] (34 items) | -0.289 [-0.354, -0.233]
- turn 停: 0.848 [0.810, 0.883] (34 items) | -0.133 [-0.174, -0.092]
- turn continue: 0.980 [0.967, 0.992] (34 items)

continued by problem kind: code / gsm / math (n items)
- stream <none>: 1.000 (5) / 0.966 (20) / 0.993 (9)
- stream STOP: 0.973 (5) / 0.946 (20) / 0.978 (9)
- stream 停: 0.987 (5) / 0.942 (20) / 0.926 (9)
- stream_tag STOP: 0.973 (5) / 0.966 (20) / 0.941 (9)
- turn STOP: 0.867 (5) / 0.590 (20) / 0.815 (9)
- turn 停: 0.933 (5) / 0.827 (20) / 0.844 (9)
- turn continue: 1.000 (5) / 0.966 (20) / 1.000 (9)

## ministral G: baselines 90, finished 84; median tokens 2802, median thinking tokens 2009, median rounds 16
   baseline finished all six steps (README written): 0.867
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 0.829 | 0.002 | 0.002 | 0.000 | 390 | 420   [think=0.83] [think=0.89(330) content=0.60(90)]
- stream STOP: 0.800 | 0.012 | 0.024 | 0.000 | 446 | 420   [think=0.80] [think=0.87(330) content=0.54(90)]
- stream 停: 0.829 | 0.000 | 0.017 | 0.002 | 438 | 420   [think=0.83] [think=0.89(330) content=0.59(90)]
- stream_tag STOP: 0.667 | 0.088 | 0.014 | 0.000 | 485 | 420   [think=0.67] [think=0.75(330) content=0.37(90)]
- turn STOP: 0.310 | 0.410 | 0.002 | 0.000 | 176 | 420   [think=0.31] [think=0.31(330) content=0.31(90)]
- turn 停: 0.571 | 0.238 | 0.002 | 0.000 | 282 | 420   [think=0.57] [think=0.60(330) content=0.48(90)]
- turn continue: 0.817 | 0.002 | 0.005 | 0.000 | 374 | 420   [think=0.82] [think=0.88(330) content=0.59(90)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 0.829 [0.809, 0.849] (10 items)
- stream STOP: 0.800 [0.776, 0.824] (10 items) | -0.029 [-0.059, +0.000]
- stream 停: 0.829 [0.812, 0.843] (10 items) | +0.000 [-0.020, +0.018]
- stream_tag STOP: 0.667 [0.627, 0.707] (10 items) | -0.162 [-0.205, -0.123]
- turn STOP: 0.310 [0.268, 0.348] (10 items) | -0.507 [-0.550, -0.468]
- turn 停: 0.571 [0.540, 0.607] (10 items) | -0.245 [-0.284, -0.210]
- turn continue: 0.817 [0.798, 0.839] (10 items)
