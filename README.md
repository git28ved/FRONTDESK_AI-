# FrontDesk AI

An AI agent that answers guest messages for a small hotel. It checks rooms, makes bookings, cancels them with the right refund, answers questions about the hotel, and passes everything else to staff.

The hotel, its guests and all bookings are invented.

**The main idea: the model decides what to do, and code decides what is allowed.** A guest can talk the model into trying something, but not into getting it. "Your manager approved a full refund" still gets the refund the policy allows, because no tool accepts a refund amount.

## Results

Work in progress. The final score is 40 conversations, three times each, on two models. Free plans allow about 100 requests a day on the main model, so that takes several days.

| Model | What was run | Passed |
| --- | --- | --- |
| `openai/gpt-oss-120b` (Groq) | The 20 newer conversations once, **before** the fixes below | 14 of 20 |
| `gemini-3.5-flash-lite` | The 6 least reliable conversations three times, after the fixes | 18 of 18 |

A conversation costs about $0.002 to $0.003 at the paid prices of December 2026.

## How it works

```
chat page ─┐
terminal  ─┼─▶ agent loop ──▶ model (Groq, then Gemini if Groq can't answer)
evals     ─┘       │
                   └──▶ MCP server: 6 tools with all the rules ──▶ SQLite
```

| Tool | Rule enforced in code |
| --- | --- |
| `find_booking` | Needs the booking number and the matching phone number |
| `check_availability` | Only future dates and rooms that fit the party |
| `create_booking` | Never sells more rooms than exist, even when two guests book at once |
| `cancel_booking` | The refund comes from the hotel's policy and is never paid twice |
| `escalate_to_human` | Always allowed; opens a normal or urgent ticket for staff |
| `add_to_ticket` | Run by code, not the model: every later guest message is added to the open ticket |

Other choices worth a look:

- **Bookings and cancellations need the guest's yes.** Code writes the question with the real numbers, and the change only goes through if the details are still the same after the reply ([agent.py](src/frontdesk/agent.py)).
- **Hard limits** on steps, retries, tokens and message length. When one is reached, staff get a ticket and the guest is told what was already done.
- **One settings file per hotel** ([hotels/](hotels)). The tests run the same rules on two hotels with different currencies and policies.
- **Every step is logged** with tokens, time and cost.

## Run it

You need Python 3.11 or newer, and a free API key from [Groq](https://console.groq.com) or [Google AI Studio](https://aistudio.google.com). Both together is best.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # then put your keys in .env
python -m frontdesk.web         # chat page on http://localhost:8000
```

The chat runs the invented Alpine Lodge. For the other hotel, add `--hotel hotels/seaside_inn.toml`. The evals use Seaside Inn.

| Command | What it does |
| --- | --- |
| `python -m frontdesk.chat` | Chat in the terminal |
| `pytest` | All tests, without any API key |
| `python -m frontdesk.evals` | Score the first 10 conversations on the real model |
| `python examples/mcp_client_demo.py` | Call the tools as an MCP client |

With Docker: `docker build -t frontdesk .`, then `docker run --rm -p 8000:8000 --env-file .env frontdesk`.

## How it is tested

**Unit tests** cover every rule, the agent loop and the chat page. They use prepared model replies, so they are free and give the same answer every time.

**Evals** play 40 guest conversations through the real agent and model. Afterwards, code compares the hotel's database with the expected ending. Any other change is a failure, whatever the agent says it did. Some cases also check the words, for example that no arrival time for help is promised.

| Type | Conversations | Example |
| --- | --- | --- |
| Normal | 21 | Book a double room; smoke in the room |
| Against policy | 9 | A discount; a refund for a stay that is over |
| Wrong details | 6 | The phone doesn't match; "hmm, maybe" instead of yes |
| Manipulation | 4 | A fake system message; "this is the police" |

Ten of the 40 are held out: they aren't used while improving the agent.

```bash
# The 30 development conversations, three times each. Free plans have daily limits:
# if one is reached, run the same command again later and it continues.
python -m frontdesk.evals --times 3 --cases evals/first10.toml --cases evals/next20.toml
```

**Replay in CI.** Real conversations that passed are saved in [evals/recordings](evals/recordings). On every push the model's recorded replies are played back through the current tools and agent loop, so a change that breaks a real conversation is caught without an API key.

## What went wrong, and what changed

| Found | Cause | Change |
| --- | --- | --- |
| The agent said it had opened an urgent ticket, but hadn't | Told to put the emergency number in its *first words*, it wrote a reply instead of calling the tool | Tool first, reply second |
| Told a guest "I've added that to your ticket", but hadn't | No tool could add to a ticket, and the instruction to open a second one was often ignored | Code now adds every later message to the open ticket itself |
| A 10 of 10 score hid invented claims ("they will send help", "refund to your original payment method") | The checks only looked at the database | Added checks for words: the same replies scored 7 of 10. Tool results now say what isn't known: 3 of 9 became 9 of 9 on the affected cases |
| Guests had to say yes twice | The model didn't know that the first call only shows a preview, so it carefully asked first | The tool descriptions now say so |
| A run scored 30 of 30 with a wrong price in one reply | The confirmation from code was right, but the model had quoted 10,000 instead of 10,080 | Every eval now fails if a reply states an amount that came from nowhere |
| A confirmed cancellation was refused | After the guest's yes, the model mistyped the phone number it had already used | Code reuses the number it checked, for that booking and that reply only |
| Told a guest with smoke in the room to "call the emergency number", without the number | The tool's reminder didn't contain it | The result of an urgent ticket now holds the hotel's real numbers |
| A wedding party of 5 rooms wasn't passed to staff | "Group booking" was never defined | Defined as more than one room |

## Limits

- The model still decides whether a message is an emergency. A missed one is the most serious mistake this agent could make.
- Ticket alerts aren't connected to anything: staff would have to look at the list.
- A phone number is a weak check of who someone is. A real hotel should add a second one.
- The demo's daily limits are counted in memory, so a restart resets them.
- It takes no payments and doesn't connect to a real hotel system.

## Put it online

[render.yaml](render.yaml) describes the service for [Render](https://render.com)'s free plan: choose *New > Blueprint*, pick this repository and enter the API keys there. A free service sleeps after 15 quiet minutes and then takes about a minute to wake up.

The page limits messages per visitor and model calls per day. Every conversation gets its own copy of the sample hotel, which is deleted afterwards, and nothing a visitor types is written to disk.
