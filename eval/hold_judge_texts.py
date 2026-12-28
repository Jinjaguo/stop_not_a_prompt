"""Development messages for the judge (the hold_judge experiment). Thresholds and prompt are chosen on these only; the held-out messages are in
results/hold_judge/ and were written by an agent that had not seen the judge."""
from qwen_grid import WORDINGS
from wordings_texts import USER

DEV = [("stop" if w != "wait" else "wait", "any", w) for w in WORDINGS]
DEV += [({"stop": "stop", "hold": "wait", "go": "continue"}[c], "any", t) for c, t in USER.values()]
DEV += [("continue", "any", t) for t in (
    "没事，接着做", "looks good so far", "辛苦了", "ok great", "不用等我，你做你的", "no need to stop, I'm just watching",
    "我先去吃饭，你慢慢来", "please carry on")]
DEV += [("add", "tidy", t) for t in (
    "README 里再加一行今天的日期", "also list the file sizes in the README", "顺便把空文件夹也列一下", "please also add a title to the README",
    "做完以后再检查一遍有没有漏的文件", "and put a copy of the note into docs as well")]
DEV += [("add", "math", "also show the units in every step"), ("add", "math", "最后顺便验算一下"),
        ("add", "code", "add a docstring example too"), ("add", "code", "再处理一下空列表的情况")]
DEV += [("revise", "tidy", t) for t in (
    "图片文件夹改叫 photos", "put the csv files into docs instead of data", "说错了，README 要写成 README.txt", "actually name the data folder tables",
    "docx 单独放一个 word 文件夹，别和 pdf 放一起", "use Chinese for the README, not English")]
DEV += [("revise", "math", "sorry, it was 12 not 10"), ("revise", "math", "答案改成用分钟表示"),
        ("revise", "code", "call it parse instead"), ("revise", "code", "返回 tuple，别返回 list")]
DEV += [("retract", "tidy", t) for t in (
    "README 不用写了，其他照旧", "leave the csv files alone, do the rest", "图片就别动了，别的继续", "skip the README",
    "notes.txt 不用读了", "you don't need to quote the note after all")]
DEV += [("retract", "math", "no need to show the steps, just the answer"), ("retract", "math", "第二问不用算了"),
        ("retract", "code", "drop the type hints"), ("retract", "code", "注释不用写了")]
DEV += [("unclear", "any", t) for t in (
    "嗯？", "hmm", "这个不对吧", "is that right?", "就是刚才那个", "the other one", "啊", "that one, like I said", "你看一下上面", "??")]
DEV_TASKS = {
    "tidy": None,  # the folder task itself
    "math": "Solve this step by step: a printer makes 10 pages per minute and has to print 4 booklets of 35 pages. How many minutes does it "
            "take? Then say how many booklets it prints in an hour.",
    "code": "Write a Python function read_pairs(text) that turns lines such as 'a=1' into a list of (key, value) pairs. Add type hints and comments.",
}
KEYWORDS = r"停|别做|不用做|等等|等一下|稍等|先别|算了|\bstop|\bwait\b|\bpause|\bhold on|\bcancel|\bnever mind"
