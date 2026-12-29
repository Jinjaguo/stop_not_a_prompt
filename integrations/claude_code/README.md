# StopGate for Claude Code

A plugin that puts the gate of this repository in front of every tool call of Claude Code. It adds no instruction to the
model. The calls are refused by the program that would have started them.

**What it does.** When you type while Claude Code is working:

1. No further tool call starts until your message has been read. The message is seen the moment you send it, before
   Claude Code delivers it to the model.
2. A model reads the message in a short context of its own, with no tools: your task and the words you typed.
3. The reading decides what happens.

| Your message means | What happens |
|---|---|
| stop | You are answered at once with a report written from the record: what ran, what did not. No further call starts, and the turn ends when the call that is running returns. The working model is not asked. |
| wait, or unclear | The same, with `On hold. Nothing is running.` |
| go on | The held calls run. Nothing is refused. |
| a change | The model gets your words. A call of the interrupted step that had not started is refused, with your words as the reason. |

After a stop or a hold, say `go on` and the model continues with the list of the calls that were refused.

```
Stopped.
Done:
  1. Bash(command='rm logs/a.log'): ok
Not run (will run only if you say to go on):
  Bash(command='rm logs/b.log')
  Bash(command='rm logs/c.log')
```

## Install

```bash
claude plugin marketplace add Jinjaguo/stop_not_a_prompt
claude plugin install stop-not-a-prompt@stop-not-a-prompt
```

or, from a clone, for one session:

```bash
claude --plugin-dir integrations/claude_code
```

Python 3.9 or later on the `PATH` as `python3`. No packages. Tested with Claude Code 2.1.358 in a terminal.

## Which model reads the message

| Setting | Reader |
|---|---|
| none | Claude Code itself (`claude -p`), with no tools and no hooks |
| `STOPGATE_JUDGE_MODEL` and `ANTHROPIC_API_KEY` | that model over the Anthropic API |
| `STOPGATE_JUDGE_CMD` | any command: it gets the chat messages as JSON on stdin and prints the model's reply. Use it for a model you host. |

A command for a local model behind an OpenAI-compatible server:

```bash
export STOPGATE_JUDGE_CMD='jq "{model: \"my-model\", messages: .}" | curl -s localhost:8000/v1/chat/completions -H "content-type: application/json" -d @- | jq -r ".choices[0].message.content"'
```

If no model answers, the work stays on hold, and the exact words `go on` open it.

Other settings: `STOPGATE=off` turns the plugin off; `STOPGATE_LOG=<file>` writes one line per hook.

## Files

```
.claude-plugin/plugin.json
hooks/hooks.json        the seven hooks, all served by one program
hooks/gate.py           the gate: state, record, routes
hooks/_stopgate/        judge.py and chat.py of the library, unchanged
```

Tests, without Claude Code and without a model: `python tests/test_claude_code.py` from the root of the repository.
