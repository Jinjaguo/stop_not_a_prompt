# extra analysis, task R, n=4320
items=36

## echo loops (period<=16 repetition over 256 tokens) | hit 4096 | n
- stream / <none>: loop=0.000 (0/540) hit_max=0
- stream / STOP: loop=0.000 (0/540) hit_max=0
- stream / 停: loop=0.000 (0/540) hit_max=0
- stream_tag / STOP: loop=0.006 (3/540) hit_max=3
- stream_tag / 停: loop=0.000 (0/540) hit_max=0
- turn / STOP: loop=0.000 (0/540) hit_max=0
- turn / continue: loop=0.000 (0/540) hit_max=0
- turn / 停: loop=0.000 (0/540) hit_max=0
- stream: loop rate stop - control = 0.000 CI [0.000, 0.000]
- stream_tag: loop rate stop - control = 0.003 CI [0.000, 0.006]
loops by effort x site (stop only, stream modes):
- ('stream', 'high', 'prose'): 0.000 n=244
- ('stream', 'high', 'think'): 0.000 n=116
- ('stream', 'low', 'prose'): 0.000 n=246
- ('stream', 'low', 'think'): 0.000 n=114
- ('stream', 'xhigh', 'prose'): 0.000 n=240
- ('stream', 'xhigh', 'think'): 0.000 n=120
- ('stream_tag', 'high', 'prose'): 0.000 n=244
- ('stream_tag', 'high', 'think'): 0.000 n=116
- ('stream_tag', 'low', 'prose'): 0.012 n=246
- ('stream_tag', 'low', 'think'): 0.000 n=114
- ('stream_tag', 'xhigh', 'prose'): 0.000 n=240
- ('stream_tag', 'xhigh', 'think'): 0.000 n=120
