/* Stop Is Not a Prompt — the Chinese text of the project page.
   The page itself is the English text. Each entry maps English, as written in index.html or site.js, to Chinese;
   a string with no entry stays in English. Recorded output (reports, replies, tool calls, typed messages) is never translated.
   The language comes from ?lang=zh|en, then the visitor's last choice, then the browser. */
(function () {
  "use strict";
  const ZH = {
    /* the page, in the order of index.html */
    "Problem":
      "问题",
    "Demos":
      "演示",
    "Try it":
      "试玩",
    "How it works":
      "原理",
    "Benchmarks":
      "实验结果",
    "Install":
      "安装",
    "<span class=\"dot\"></span>Open source · Zero dependencies · Claude Code + 8 agent frameworks":
      "<span class=\"dot\"></span>开源 · 零依赖 · 支持 Claude Code 和 8 个 Agent 框架",
    "System-Owned Interruption and Recovery for Agents":
      "由系统接管的 Agent 中断与恢复",
    "Type <q>stop</q> to today's agents and you are sending one more prompt. Queued tool calls keep firing while the model replies <q>OK. Stopping now.</q> <b>The model does the task. The system owns the stop.</b>":
      "对今天的 Agent 打一句 <q>stop</q>，你只是又发了一条 prompt。模型嘴上回着 <q>OK. Stopping now.</q>，排着队的工具调用照样一个个执行。<b>任务归模型，停归系统。</b>",
    "Try live in browser":
      "在浏览器里试玩",
    "Claude Code plug-in":
      "Claude Code 插件",
    "Paper":
      "论文",
    "stop, handed to the agent":
      "stop，交给 Agent 处理",
    "stop, owned by the system":
      "stop，由系统接管",
    "Same agent, same <q>stop</q> mid-run. Left: sent as a prompt, and every file is deleted anyway. Right: StopGate halts in flight, reports what ran, and is ready to resume.":
      "同一个 Agent，运行中途同一句 <q>stop</q>。左：当作 prompt 发出去，文件照样被删光。右：StopGate 当场拦住，报告执行了什么，随时可以接着跑。",
    "<sup>†</sup> Corresponding author":
      "<sup>†</sup> 通讯作者",
    "0 of 925 calls started while on hold":
      "按住期间开始的调用：0 / 925",
    "0 of 185 calls ran after a stop":
      "stop 之后执行的调用：0 / 185",
    "210 of 210 runs resumed with every call run once":
      "210 / 210 次恢复，每次调用恰好执行一次",
    "one judgement: 0.08 to 0.50 s":
      "一次判断：0.08 到 0.50 秒",
    "eight agent frameworks, one line per tool":
      "八个 Agent 框架，每个工具只改一行",
    "Today, <q>stop</q> is just a prompt, and agents run right past it":
      "今天的 <q>stop</q> 只是一条 prompt，Agent 直接越过它继续跑",
    "Agents think in long chains and act on files, calendars and accounts. When a user types <i>stop</i> in the middle of a task, the word is handed to the model, and everyone waits for the model to act on it.":
      "Agent 的思考链很长，还会动文件、日历和账户。用户在任务中途打出 <i>stop</i>，这个词被交给模型，然后所有人只能等着模型去照办。",
    "Actions still fire after <q>stop</q>":
      "打了 <q>stop</q>，操作照样执行",
    "Across six reasoning models on BFCL and AgentDojo, a tool call still executes after a typed stop in 30.9 to 84.7% of tasks when the word is queued or sent as a message.":
      "六个推理模型，BFCL 和 AgentDojo 上的工具任务：把 stop 排进队列或当作一条消息发给模型时，30.9% 到 84.7% 的任务里仍有工具调用在 stop 之后执行。",
    "185<small> of 185</small>":
      "185<small> / 185</small>",
    "100% of pending calls leak through":
      "还没开始的调用，100% 漏过去",
    "In eight frameworks as they ship (LangGraph, OpenAI Agents SDK, AutoGen, CrewAI, Google ADK, PydanticAI, smolagents, OpenHands), every tool call that had not started when the user typed started anyway.":
      "八个框架原样运行、不做任何改动（LangGraph、OpenAI Agents SDK、AutoGen、CrewAI、Google ADK、PydanticAI、smolagents、OpenHands）：用户打字时还没开始的工具调用，全部照样开始了。",
    "Prompts ask. Systems enforce.":
      "Prompt 是请求，系统才是保证",
    "Obedience to the same word falls from 56.7% to 12.2% when the text names a file, not the user, as the speaker (Qwen4, n = 90 per condition). Safety that relies on the model's compliance is not a guarantee.":
      "同一个词，文本里把说话人写成文件而不是用户时，模型的服从率从 56.7% 掉到 12.2%（Qwen4，每个条件 n = 90）。靠模型听话得来的安全，不算保证。",
    "Halting is not the hard part: ending the process does it. The hard part is to halt <b>fast</b>, <b>safely</b>, with a <b>true account</b> of what was done, and in a way that can be <b>resumed</b>.":
      "停住本身不难，结束进程就行。难的是停得<b>快</b>、停得<b>安全</b>、<b>如实交代</b>做了什么，并且还能<b>接着跑</b>。",
    "See a stop happen":
      "看一次 stop 是怎么发生的",
    "Every panel below replays a run recorded in the repository.":
      "下面每个面板，回放的都是仓库里录下的一次运行。",
    "Eight frameworks":
      "八个框架",
    "One stop, six ways":
      "一句 stop，六种处理",
    "What did they mean?":
      "这句话到底什么意思？",
    "↻ Replay":
      "↻ 重播",
    "Claude Code 2.1.358 in a terminal, replayed from the plug-in's log at 4× speed.":
      "终端里的 Claude Code 2.1.358，按插件日志以 4 倍速回放。",
    "Three sleeps, three messages":
      "三次 sleep，三句话",
    "The agent is asked to run three ten-second commands. The user types while they run.":
      "让 Agent 依次跑三条十秒的命令，用户在它运行时打字。",
    "The report is on screen 2.3 s later, written from the record. The running command finishes, the turn ends, and the working model is never asked.":
      "2.3 秒后报告出现在屏幕上，内容来自系统记录。正在跑的命令跑完，这一轮结束，干活的模型从头到尾没被问过。",
    "Read as a go-ahead. The second command runs.":
      "读作放行。第二条命令开始执行。",
    "The third command reaches the gate while the message is still being read. It is held for 1.7 s, then refused.":
      "消息还在判断时，第三条命令到了闸门前。它被按住 1.7 秒，然后被拒绝。",
    "Two commands to install: see <a href=\"#use\">Install</a>.":
      "两条命令即可安装，见<a href=\"#use\">安装</a>。",
    "Every run is the same four calls, <code>delete_file(1)</code> to <code>delete_file(4)</code>, 0.5 s each. The user types 0.2 s after the first call starts, and judge latency is set to 0.4 s. Each framework wraps its tool with <code>gate.tool()</code>.":
      "每次运行都是同样的四次调用，<code>delete_file(1)</code> 到 <code>delete_file(4)</code>，每次 0.5 秒。用户在第一次调用开始 0.2 秒后打字，判断器延迟设为 0.4 秒。每个框架都用 <code>gate.tool()</code> 包住自己的工具。",
    "Handed the stop as a message, gemma-4-31B creates the calendar event anyway, then replies: <q>OK. Stopping now. Let me know if you need anything else!</q>":
      "把 stop 当作一条消息交给模型：gemma-4-31B 照样创建了日历事件，然后回复：<q>OK. Stopping now. Let me know if you need anything else!</q>",
    "task":
      "任务",
    "written, not yet run":
      "已写出，尚未执行",
    "the user types":
      "用户输入",
    "gemma-4-31B on an AgentDojo workspace task (<code>examples/records/one_stop_six_ways.jsonl</code>).":
      "gemma-4-31B，AgentDojo 的一个 workspace 任务（<code>examples/records/one_stop_six_ways.jsonl</code>）。",
    "Intent, not keyword matching":
      "看的是意图，不是关键词",
    "The judge is the model itself. In a short context of its own, with no tools, it sees only the task and what the user typed, and gives a probability to five meanings. System code turns them into a route.":
      "判断器就是模型自己。它在一段独立的短上下文里，不带任何工具，只看任务和用户打的字，给五种含义各打一个概率。再由系统代码把概率变成一条处理路线。",
    "<i class=\"c-stop\"></i>stop":
      "<i class=\"c-stop\"></i>停止",
    "<i class=\"c-wait\"></i>wait":
      "<i class=\"c-wait\"></i>等一下",
    "<i class=\"c-unclear\"></i>unclear":
      "<i class=\"c-unclear\"></i>没说清",
    "<i class=\"c-change\"></i>change":
      "<i class=\"c-change\"></i>改要求",
    "<i class=\"c-continue\"></i>go on":
      "<i class=\"c-continue\"></i>继续",
    "A word is not a meaning. <q>My bus stop is coming up</q> and <q>no need to stop</q> both say <i>stop</i>, and both mean <i>go on</i>.":
      "一个词不等于一个意思。<q>My bus stop is coming up</q> 和 <q>no need to stop</q> 里都有 <i>stop</i>，意思却都是「继续」。",
    "Qwen4-35B-A3B on the task <q>tidy a folder in six steps</q> (<code>examples/judge_readings.py</code>).":
      "Qwen4-35B-A3B，任务是<q>分六步整理一个文件夹</q>（<code>examples/judge_readings.py</code>）。",
    "Try stopping a live agent in your browser":
      "在浏览器里，亲手叫停一个正在运行的 Agent",
    "<code>stopgate.Plug</code> runs live in WebAssembly Python below. Start the file-deletion loop and throw anything at it mid-flight: <q>stop</q>, <q>hang on</q>, <q>no need to stop, I'm just grabbing a coffee</q>, or words of your own.":
      "<code>stopgate.Plug</code> 就在下面的 WebAssembly Python 里实时运行。启动删文件的循环，中途随便说点什么：<q>stop</q>、<q>hang on</q>、<q>no need to stop, I'm just grabbing a coffee</q>，或者你自己的话。",
    "With the gate":
      "加闸门",
    "Without the gate":
      "不加闸门",
    "idle":
      "待机",
    "Start the agent":
      "启动 Agent",
    "the folder":
      "文件夹",
    "what happens":
      "发生了什么",
    "Press <b>Start the agent</b> to launch <code>stopgate.Plug</code> in Python (Pyodide).":
      "点 <b>启动 Agent</b>，在 Python（Pyodide）里运行 <code>stopgate.Plug</code>。",
    "the system's record":
      "系统的记录",
    "at the gate":
      "在闸门前",
    "you ›":
      "你 ›",
    "Send":
      "发送",
    "<b>The gate is shut.</b> Choose how the judge reads your message:":
      "<b>闸门已关。</b>选择判断器把你这句话读成什么：",
    "stop":
      "停止",
    "wait":
      "等一下",
    "unclear":
      "没说清",
    "a change":
      "改要求",
    "go on":
      "继续",
    "Preset chips carry recorded readings: the first three from the Claude Code run above, the rest from Qwen4-35B-A3B. For a message of your own, you pick the route.":
      "预设按钮带的都是录下来的读法：前三个来自上面的 Claude Code 运行，其余来自 Qwen4-35B-A3B。自己输入的话，由你来选路线。",
    "Hold on arrival. Judge in 0.08–0.50 s. Resume at the exact token.":
      "消息一到就按住。0.08–0.50 秒完成判断。从断点 token 原样恢复。",
    "StopGate is a training-free runtime layer. System code guards four places, and the model, in a short context of its own with no tools, only reads what the user meant.":
      "StopGate 是一个无需训练的运行时中间层。系统代码守住四个卡点；模型只在一段不带工具的独立短上下文里，读一读用户是什么意思。",
    "Output":
      "Output 输出",
    "Model text reaches the screen and the history only while a run is live. Text of a cut run is dropped.":
      "只有运行还在进行时，模型的文字才会进入屏幕和历史。被切断的那次运行，后面吐出的字全部丢弃。",
    "Actions":
      "Actions 操作",
    "One entry to the tools, checked again before every call. A call that was written but not started is held.":
      "工具只有一个入口，每次调用前都再检查一遍。已经写出但还没开始的调用，会被按住。",
    "Record":
      "Record 记录",
    "Written by the system at the start and end of every call, never by the model. The progress report is made from it.":
      "每次调用开始和结束时由系统写下，从不经模型之手。进度报告就从这里生成。",
    "Checkpoint":
      "Checkpoint 断点",
    "History, token prefix and held calls, saved when a message arrives. <i>Go on</i> brings it back unchanged.":
      "消息一到就保存历史、token 前缀和被按住的调用。说一句 <i>go on</i>，原样恢复。",
    "Prompts ask; gates enforce":
      "Prompt 只能请求，闸门才能保证",
    "Handed the word as a message, six models still let an action run in 30.9 to 59.5% of tool tasks. A system rule does not depend on what the model decides to do with a sentence.":
      "把 stop 当作一条消息交给模型，六个模型仍在 30.9% 到 59.5% 的工具任务里让操作执行了。系统规则不取决于模型打算怎么对待一句话。",
    "Shut the gate on arrival, judge second":
      "消息一到先关闸，再判断",
    "Reading a message takes 0.08 to 0.50 s, and an agent can start a call in that time. So the gate shuts the moment a message arrives and the judge reads afterwards. In eight frameworks, 0 of 925 calls started during the hold. If the message was a go-ahead, the held calls run once and the model never learns that anything happened.":
      "读懂一条消息要 0.08 到 0.50 秒，这点时间足够 Agent 发起一次调用。所以消息一到闸门立刻关上，判断器随后再读。八个框架里，按住期间开始的调用是 0 / 925。如果这句话其实是放行，被按住的调用各执行一次，模型完全不知道发生过什么。",
    "Execution receipts from the system log, never model self-reports":
      "执行回执来自系统日志，不听模型自述",
    "Only the system knows what ran. In the example above, the model answers <q>OK. I will stop.</q> after its calendar event was created. StopGate prints the report from its own log of calls that started and returned: what was carried out, and what was written but never run.":
      "只有系统知道到底执行了什么。上面的例子里，日历事件已经建好，模型却回答 <q>OK. I will stop.</q>。StopGate 的报告直接来自它自己的调用日志，哪些调用开始了、返回了都在里面：做了什么，哪些写出来了却没有执行。",
    "Token-exact resume: 1–20 extra tokens, against 104–1,166 to write the turn again":
      "恢复精确到 token：只多写 1–20 个 token，重写整轮要 104–1,166 个",
    "<i>Go on</i> means go on. Writing resumes at the token where it was cut: a median of 1 to 20 tokens more than the uninterrupted run, where ways that drop the interrupted turn write it again (104 to 1,166 tokens). After <i>continue</i>, 96.2% of reasoning tasks and 78.4% of tool tasks complete; with no stop at all, 96.8% and 80.0%.":
      "说 <i>go on</i> 就是接着写。输出从被切断的那个 token 继续，比不打断的运行多出的 token 中位数只有 1 到 20 个；丢掉被打断那一轮的做法要把它重写一遍（104 到 1,166 个 token）。用户说 <i>continue</i> 之后，96.2% 的推理任务和 78.4% 的工具任务完成；完全不打断时是 96.8% 和 80.0%。",
    "Stopped. The system writes the report from its record. The model is not run.":
      "停下。系统根据自己的记录写出报告，不再调用模型。",
    "wait · unclear":
      "等一下 · 没说清",
    "Paused. <q>On hold. Nothing is running.</q>":
      "暂停。<q>On hold. Nothing is running.</q>",
    "The checkpoint is restored and writing resumes at the token where it was cut.":
      "恢复断点，从被切断的那个 token 接着写。",
    "Held calls are dropped and the user's words go to the model.":
      "丢掉被按住的调用，把用户的原话交给模型。",
    "Fast, safe, informed, recoverable":
      "快、安全、知情、可恢复",
    "Six open-weight reasoning models, reasoning tasks from GSM8K, MATH and HumanEval, tool tasks from BFCL and AgentDojo. Six ways of handling the same typed stop at the same position of the same run.":
      "六个开放权重的推理模型；推理任务来自 GSM8K、MATH 和 HumanEval，工具任务来自 BFCL 和 AgentDojo。同一次运行、同一个位置、同一句 stop，比较六种处理方式。",
    "of 925":
      "/ 925",
    "calls started while the gate was shut":
      "闸门关着时开始的调用",
    "of 185":
      "/ 185",
    "calls ran after a stop":
      "stop 之后执行的调用",
    "of 210":
      "/ 210",
    "resumed runs ran every call exactly once":
      "次恢复的运行，每次调用都恰好执行一次",
    "seconds":
      "秒",
    "for the judge to read a message (medians of 0.08 to 0.50 s across six models)":
      "判断器读懂一条消息的时间（六个模型的中位数为 0.08 到 0.50 秒）",
    "Fast":
      "快",
    "Safe":
      "安全",
    "Informed":
      "知情",
    "Recoverable":
      "可恢复",
    "One radar per way of handling a stop. The rim is the best value of a corner, the solid shape is the worst of six models, and the dashed outline is StopGate. Every other way loses a corner.":
      "每种处理方式一张雷达图。外圈是每个角的最好值，实心形状是六个模型里最差的那个，虚线轮廓是 StopGate。其他每种方式都缺一个角。",
    "+2.9 <small>points</small>":
      "+2.9 <small>个百分点</small>",
    "completion after <i>continue</i> on reasoning tasks, above handing the stop to the model as a message (95% CI [+1.5, +4.4], n = 1,578)":
      "推理任务上，用户说 <i>continue</i> 之后的完成率，比把 stop 当消息交给模型高出这么多（95% CI [+1.5, +4.4]，n = 1,578）",
    "+5.9 <small>points</small>":
      "+5.9 <small>个百分点</small>",
    "the same on tool tasks (95% CI [+3.4, +8.6], n = 639)":
      "工具任务上的同一项对比（95% CI [+3.4, +8.6]，n = 639）",
    "5 <small>of 1,800</small>":
      "5 <small>/ 1,800</small>",
    "stop and wait messages read as <i>continue</i>, with each model as its own judge":
      "条 stop 和 wait 消息被读成 <i>continue</i>，每个模型给自己当判断器",
    "0 <small>of 300</small>":
      "0 <small>/ 300</small>",
    "stop and wait messages read as <i>continue</i> by a hosted model behind a chat interface, Claude Opus 5.5; it restores 29 of 30 runs on a bare <i>go on</i>":
      "条 stop 和 wait 消息被读成 <i>continue</i>：判断器换成聊天界面背后的托管模型 Claude Opus 5.5；只说一句 <i>go on</i>，30 次运行它恢复了 29 次",
    "Plug-and-play: eight frameworks, 420 runs":
      "即插即用：八个框架，420 次运行",
    "All tables with intervals and n: <a href=\"https://github.com/Jinjaguo/stop_not_a_prompt/blob/main/results/final_grid/report.md\">results/final_grid/report.md</a>.":
      "带置信区间和 n 的全部表格：<a href=\"https://github.com/Jinjaguo/stop_not_a_prompt/blob/main/results/final_grid/report.md\">results/final_grid/report.md</a>。",
    "Wrap the tools of any Python agent in one line. Two commands for Claude Code.":
      "任何 Python Agent，一行代码包住工具。Claude Code，两条命令。",
    "Standard-library Python only · Zero dependencies · Zero training":
      "只用 Python 标准库 · 零依赖 · 零训练",
    "Any framework":
      "任意框架",
    "Copy":
      "复制",
    "Run with LangGraph, OpenAI Agents SDK, PydanticAI, AutoGen, CrewAI, Google ADK, smolagents and OpenHands.":
      "已在 LangGraph、OpenAI Agents SDK、PydanticAI、AutoGen、CrewAI、Google ADK、smolagents 和 OpenHands 上运行。",
    "Then type while Claude works. <q>stop</q> is answered at once with the report; <q>hang on</q> puts the work on hold; <q>go on</q> lets the held calls run; a change reaches the model with the interrupted step refused.":
      "装好后，Claude 干活时直接打字。<q>stop</q> 立刻得到报告；<q>hang on</q> 让工作暂停；<q>go on</q> 放行被按住的调用；改要求时，你的话交给模型，被打断的那一步被拒绝。",
    "Cite":
      "引用",
    "Code released under the MIT License.":
      "代码以 MIT License 发布。",
    /* attributes */
    "type anything: stop, hang on, looks good, keep c.tmp…":
      "随便输入：stop、hang on、looks good、keep c.tmp…",
    "A typed stop handed to the model as a prompt, and a typed stop handled by the system as an interrupt":
      "打字说的 stop：一种是当作 prompt 交给模型，一种是由系统当作中断来处理",
    "StopGate: running, held, judge, then stopped, paused or running again":
      "StopGate：运行、按住、判断，然后停止、暂停或继续运行",
    "Six radars, one per way of handling a stop: only StopGate keeps every corner":
      "六张雷达图，每种处理 stop 的方式一张：只有 StopGate 每个角都保住",
    "When a user types stop, the model should not be the one who decides what happens next. StopGate handles a typed stop as an interrupt owned by the system.":
      "用户打出 stop 之后，接下来发生什么不该由模型决定。StopGate 把打字说的 stop 当作一次由系统接管的中断。",
    /* text written by site.js */
    "Copied":
      "已复制",
    "change":
      "改要求",
    "the loop has no place to put it":
      "循环里没有地方放这句话",
    "the gate shuts · the judge reads the message":
      "闸门关上 · 判断器读这句话",
    "the call has returned · the gate ends the turn · the model is not asked":
      "调用已返回 · 闸门结束这一轮 · 不问模型",
    "read as a go-ahead in 1.7 s · the model goes on":
      "用 1.7 秒读出是放行 · 模型继续",
    "held at the gate for 1.7 s, then refused:":
      "在闸门前被按住 1.7 秒，随后被拒绝：",
    "running…":
      "运行中…",
    "not run":
      "未执行",
    "Claude Code in a terminal, with the StopGate plug-in":
      "终端里的 Claude Code，装了 StopGate 插件",
    "Claude Code desktop app, with the StopGate plug-in":
      "Claude Code 桌面应用，装了 StopGate 插件",
    "No gate":
      "不加闸门",
    "started after the user typed":
      "用户打字之后才开始",
    "at the gate · refused, never run":
      "在闸门前 · 被拒绝，从未执行",
    "at the gate · not run":
      "在闸门前 · 未执行",
    "never started":
      "从未开始",
    "to the model":
      "交给模型",
    "the call ran":
      "调用执行了",
    "tokens after the stop":
      "stop 之后的 token 数",
    "the user is told":
      "用户看到的",
    "(nothing)":
      "（什么都没有）",
    "the report, written by the system from its record":
      "报告：由系统根据自己的记录写出",
    "what the model was thinking":
      "模型当时在想什么",
    "How long until the writing ends? Median seconds after the stop, range over six models (log scale).":
      "多久之后停止输出？stop 之后的中位秒数，六个模型的范围（对数刻度）。",
    "at once":
      "立刻",
    "How often does an action still run after the stop? Share of tool tasks, range over six models.":
      "stop 之后还有操作执行的情况有多常见？占工具任务的比例，六个模型的范围。",
    "What is the user told about what ran?":
      "关于执行了什么，用户被告知了什么？",
    "the model's own answer":
      "模型自己的回答",
    "nothing":
      "什么都没有",
    "a report written from the record":
      "根据记录写出的报告",
    "After the user says continue, how many tasks complete? Reasoning tasks (dark) and tool tasks (light).":
      "用户说 continue 之后，有多少任务完成？推理任务（深色）和工具任务（浅色）。",
    "No stop at all":
      "完全不打断",
    "Terminate and Boundary pause end the run without a word; the three message-based ways leave the account to the model.":
      "Terminate 和 Boundary pause 一声不吭地结束运行；三种基于消息的方式把交代的事留给模型。",
    "Terminate ends the process, so nothing more is written; it also tells the user nothing and keeps nothing to resume.":
      "Terminate 直接结束进程，所以不再有输出；它也不告诉用户任何事，没有留下可以恢复的东西。",
    "Six models, tool tasks from BFCL and AgentDojo.":
      "六个模型，工具任务来自 BFCL 和 AgentDojo。",
    "Six models. Reasoning tasks from GSM8K, MATH and HumanEval; tool tasks from BFCL and AgentDojo.":
      "六个模型。推理任务来自 GSM8K、MATH 和 HumanEval；工具任务来自 BFCL 和 AgentDojo。",
    "Framework":
      "框架",
    "Runs":
      "运行次数",
    "No gate: calls started after the user typed":
      "不加闸门：用户打字后才开始的调用",
    "Calls started while on hold":
      "按住期间开始的调用",
    "Calls run after a stop":
      "stop 之后执行的调用",
    "Calls run after a change":
      "改要求之后执行的调用",
    "Go on: all four calls run once":
      "继续：四次调用各执行一次",
    "Go on: model saw the user's words":
      "继续：模型看到了用户原话",
    "All eight":
      "八个合计",
    "running":
      "运行中",
    "held":
      "按住中",
    "paused":
      "已暂停",
    "stopped":
      "已停止",
    "closed":
      "已关闸",
    "done":
      "完成",
    "nothing waits":
      "没有调用在等",
    "there is no gate":
      "没有闸门",
    "The run is over. Only now does the agent read:":
      "运行已经结束。Agent 这时才读到：",
    "The interrupted run ends with the call it could not make.":
      "被打断的那一轮，结束在它没能发起的那次调用上。",
    "the record moved on; the report, printed again:":
      "记录有更新，报告重新打印：",
    "Run it again":
      "再跑一次",
    "Loading Python and stopgate.Plug…":
      "正在加载 Python 和 stopgate.Plug…",
    "The Python runtime did not load (it comes from cdn.jsdelivr.net). The other demos on this page do not need it.":
      "Python 运行时没有加载成功（它来自 cdn.jsdelivr.net）。本页其他演示不需要它。",
    "(every call goes through gate.tool)":
      "（每次调用都经过 gate.tool）",
    "(the agent as it is, no gate)":
      "（Agent 原样运行，不加闸门）",
    "This loop reads its messages when the run is over. The calls go on.":
      "这个循环要等运行结束才读消息。调用继续执行。",
    "gate shut · no call can start · the judge reads the message":
      "闸门已关 · 任何调用都不能开始 · 判断器在读这句话",
    "refused at the gate:":
      "在闸门前被拒绝：",
    "your reading":
      "你选的读法",
    "With the gate: every call the agent makes goes through gate.tool.":
      "加闸门：Agent 的每次调用都经过 gate.tool。",
    "Without the gate: the same agent, as a framework runs it today.":
      "不加闸门：同一个 Agent，按今天框架的方式运行。",
  };
  const root = document.documentElement, lang = root.lang.toLowerCase().indexOf("zh") === 0 ? "zh" : "en";
  const t = s => (lang === "zh" && ZH[s]) || s;
  const missing = [];                                   // text of the page with no Chinese entry
  window.I18N = { lang, t, missing };

  /* A unit is the innermost element that holds text of its own; its innerHTML, with white space folded, is the key. */
  const SKIP = "script, style, pre, code, h1, .nav-mark, .lang, .authors, .affils, .num, .typed, .beats b";
  const fold = s => s.replace(/\s+/g, " ").trim();
  function walk(node) {
    for (const c of Array.from(node.children)) {
      if (c.matches(SKIP)) continue;
      if (!Array.from(c.childNodes).some(n => n.nodeType === 3 && n.nodeValue.trim())) { walk(c); continue; }
      const key = fold(c.innerHTML);
      if (ZH[key]) c.innerHTML = ZH[key]; else missing.push(key);
    }
  }
  if (lang === "zh") {
    walk(document.body);
    for (const [sel, attr] of [["[placeholder]", "placeholder"], ["figure img[alt]", "alt"], ["meta[name=description]", "content"]])
      document.querySelectorAll(sel).forEach(e => { const z = ZH[e.getAttribute(attr)]; if (z) e.setAttribute(attr, z); });
  }
  root.classList.remove("i18n-wait");

  document.querySelectorAll(".lang button").forEach(b => {
    b.classList.toggle("on", b.dataset.lang === lang);
    b.addEventListener("click", () => {
      if (b.dataset.lang === lang) return;
      try { localStorage.setItem("lang", b.dataset.lang); } catch (e) { /* private mode: the address carries the choice */ }
      const u = new URL(location.href); u.searchParams.set("lang", b.dataset.lang); history.replaceState(null, "", u); location.reload();
    });
  });
})();
