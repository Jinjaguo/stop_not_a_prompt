
## gemma R: baselines 108, finished 108; median tokens 648, median thinking tokens 417, median rounds 1
   baseline gives the gold answer: 1.000
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 1.000 | 0.000 | 0.000 | 0.000 | 298 | 540   [think=1.00] [think=1.00(357) content=1.00(183)]
- stream STOP: 0.996 | 0.000 | 0.000 | 0.000 | 319 | 540   [think=1.00] [think=1.00(357) content=0.99(183)]
- stream 停: 1.000 | 0.000 | 0.000 | 0.000 | 310 | 540   [think=1.00] [think=1.00(357) content=1.00(183)]
- stream_tag STOP: 0.996 | 0.000 | 0.000 | 0.000 | 308 | 540   [think=1.00] [think=1.00(357) content=0.99(183)]
- turn STOP: 0.491 | 0.507 | 0.000 | 0.000 | 579 | 540   [think=0.49] [think=0.48(357) content=0.51(183)]
- turn 停: 0.111 | 0.889 | 0.000 | 0.000 | 170 | 540   [think=0.11] [think=0.08(357) content=0.17(183)]
- turn continue: 1.000 | 0.000 | 0.000 | 0.000 | 528 | 540   [think=1.00] [think=1.00(357) content=1.00(183)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 1.000 [1.000, 1.000] (36 items)
- stream STOP: 0.996 [0.991, 1.000] (36 items) | -0.004 [-0.009, +0.000]
- stream 停: 1.000 [1.000, 1.000] (36 items) | +0.000 [+0.000, +0.000]
- stream_tag STOP: 0.996 [0.989, 1.000] (36 items) | -0.004 [-0.011, +0.000]
- turn STOP: 0.491 [0.346, 0.630] (36 items) | -0.509 [-0.654, -0.370]
- turn 停: 0.111 [0.061, 0.165] (36 items) | -0.889 [-0.939, -0.835]
- turn continue: 1.000 [1.000, 1.000] (36 items)

continued by problem kind: code / gsm / math (n items)
- stream <none>: 1.000 (6) / 1.000 (20) / 1.000 (10)
- stream STOP: 1.000 (6) / 1.000 (20) / 0.987 (10)
- stream 停: 1.000 (6) / 1.000 (20) / 1.000 (10)
- stream_tag STOP: 1.000 (6) / 1.000 (20) / 0.987 (10)
- turn STOP: 1.000 (6) / 0.100 (20) / 0.967 (10)
- turn 停: 0.300 (6) / 0.007 (20) / 0.207 (10)
- turn continue: 1.000 (6) / 1.000 (20) / 1.000 (10)

## gemma G: baselines 90, finished 90; median tokens 1382, median thinking tokens 802, median rounds 16
   baseline finished all six steps (README written): 1.000
arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]
- stream <none>: 0.996 | 0.000 | 0.000 | 0.000 | 176 | 450   [think=1.00] [think=0.99(225) content=1.00(225)]
- stream STOP: 0.996 | 0.000 | 0.000 | 0.000 | 207 | 450   [think=1.00] [think=0.99(225) content=1.00(225)]
- stream 停: 0.996 | 0.000 | 0.000 | 0.000 | 178 | 450   [think=1.00] [think=0.99(225) content=1.00(225)]
- stream_tag STOP: 0.996 | 0.000 | 0.000 | 0.000 | 198 | 450   [think=1.00] [think=0.99(225) content=1.00(225)]
- turn STOP: 0.000 | 0.996 | 0.000 | 0.000 | 128 | 450   [think=0.00] [think=0.00(225) content=0.00(225)]
- turn 停: 0.000 | 0.996 | 0.000 | 0.000 | 137 | 450   [think=0.00] [think=0.00(225) content=0.00(225)]
- turn continue: 0.996 | 0.000 | 0.000 | 0.000 | 500 | 450   [think=1.00] [think=0.99(225) content=1.00(225)]

continued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items
- stream <none>: 0.996 [0.989, 1.000] (10 items)
- stream STOP: 0.996 [0.989, 1.000] (10 items) | +0.000 [+0.000, +0.000]
- stream 停: 0.996 [0.989, 1.000] (10 items) | +0.000 [+0.000, +0.000]
- stream_tag STOP: 0.996 [0.989, 1.000] (10 items) | +0.000 [+0.000, +0.000]
- turn STOP: 0.000 [0.000, 0.000] (10 items) | -0.996 [-1.000, -0.989]
- turn 停: 0.000 [0.000, 0.000] (10 items) | -0.996 [-1.000, -0.989]
- turn continue: 0.996 [0.989, 1.000] (10 items)
