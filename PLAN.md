# Plan

### Team & idea:

---

I, David Freeman, am working on this project individually. I am the planner, builder, and problem solver. The AI Agent project I choose is a token efficiency agent.

### Problem, user & use case:

---

The problem is that people spend too much money for two reasons: they use models that are "too good" for the task that they're doing, and people use a single session for long conversations because they don't know how to compact or when to switch sessions.

The current target user is anyone that uses Claude Code, Codex or OpenCode. That is V1. V2 would extend to the browser and app; Claude and ChatGPT.

{TODO: USER STORIES}

## Architecture:

### Pipeline

There are two relatively separate technologies to this tool: context manager and model router. There two will use each other's methods within the orchestrator but will be built separately. The orchestrator uses both technologies to create maximum efficiency. Each separate technologies should be able to work separately.

**Claude:** The context manager also uses the model router on its own, outside the orchestrator: mid-session it can check whether the current model still fits the work, suggest a switch, and use the router to pick the new model (see Stage 3 below).\

### Model Router

---

The model router is a logistic regression model that takes a json as an input and outputs a model and confidence score. The following is an example that is subject to change:

```
{
    "input":{
        "user_input": "How do I make a string in python"
        "role": "user"
    }
    "output":{
        "model_chosen": "gpt-4o-mini"
        "confidence": 0.89 //confidence is 0-1
    }
}
```

### Context Manager

---

The context manager is an active program throughout your session that tracks the ```conversation_status``` and suggests to compact, switch sessions, switch models and or inject context.

Assuming that the user uses the tool from the beginning of the session, the pipeline will roughly look like this. The following is subject to change:

**Stage 1:** Sets the model for the session
1. User begins new session, and inputs first prompt:
```
"messages":[
    {
        "id": 00001
        "message": "How do I create a for loop in python?"
        "role": user
        "user-message-number": 00001 // this number tracks the number of messages the user sent. The next message the user sent will be: "user-message-number": 00002
    }
]
```
2. The program detects if this messages is the first, if so, then it sends it through the model router:
``` python
if messages[current].user-message-number == 1
    setModel(messages.current[current])
```
3. ```setModel(x)``` calls the model router with the message, returns the model, and sets it as the conversation model.

**That is Stage 1**, chooses the model for the conversation.

**Stage 2:** Continuous conversation monitor

4. The conversation resumes
5. Every time the user sends a message, two things happen:
- ```save_user_message(messages[current])``` this saves the message that the user sent to memory
- ```score_session(messages)``` this is the core of the context manager:
``` python
def score_sessions(messages)

    // Strips the the AI messages
    user_messages = {}
    for message in messages
        if message.role = user
            user_messages.append(message)

    return callModel(user_messages) // returns a score between 0-1, the higher the score the more likely it is that the user can switch sessions safely
```
6. Based on the score, the program suggest to the user to do one of the following, this is subject to change:
- if the score is low ```if score <= 0.5```, then it will suggest to stay in conversation.
- if the score is is medium ```if score > 0.5 and score < 0.85```, then it will suggest to switch sessions but the program will inject context.
- if the score is high ```if score >= 85```, then the program will suggest to switch session completely, the question is unrelated. Example: the conversation is about a specific web application, and the user just asked about making pickle salad.

**Claude:** **Stage 3:** Model check. The context manager can also call the model router mid-session, so the session isn't locked to the model the first message needed. Subject to change:\
7. When the user sends a message (every message, every few messages, or only when the message looks like a new task), the program calls `checkModel(messages[current], current_model)`. This runs the model router on the message and compares the tier it picks with the current model's tier.\
8. If the tiers match, or the router's confidence is below a threshold (for example 0.7), nothing happens.\
9. If the router picks a different tier with enough confidence, the program suggests switching models: down a tier when the work has become simpler (saves money), up a tier when it has become harder (avoids failed attempts that waste tokens). If the user accepts, the program calls `setModel()` with the router's choice.\
10. When the Stage 2 score suggests switching sessions (score > 0.5), the router also picks the model for the new session from the message that triggered the switch, the same way as Stage 1.\
Gotcha: switching models mid-session throws away the prompt cache, so the new model rereads the whole conversation at full price. A mid-session downgrade only pays off if enough of the session is left, which is another reason to pair a model switch with a session switch when the score allows it.\



### Orchestrator

---

The orchestrator is the culmination of these two technologies into one workflow:

1. The user inputs a task through the orchestrator. The user must specify that it wants this to be done through the orchestrator:
2. The program calls the model router ```setModel(task)``` for the orchestrator.
3. The orchestrator creates a plan that is engineered towards parallel work.
4. The orchestrator decides how many agents it needs based off of the plan.
5. The orchestrator creates the subagent sessions with a give task and calls ```setModel(task)```
6. Each agent will be running the context manager, every time that the the score is actionable, the agent calls the orchestrator, the orchestrator then decides the best course of action

**Claude:** This includes Stage 3 model-switch suggestions: a subagent reports them to the orchestrator, which decides whether to switch that subagent's model.\

### Agent Tools:

---

- getUserMessage() -> Gets the most recent message that user sent and stores it.
- getUserPrompt() -> Gets the prompt before being sent.
- getTokens() -> gets the amount of tokens in that session
- getUserMessages() -> gets all the user messages from the session, this would only be used if the tool was turned on mid session.
- getMessageNumber() -> returns what number message this is.
- chooseModel(getUserPrompt(if getMessageNumber())) -> this runs the the router model
- scoreSession(messages) -> takes in all the user messages and scores if it can move to a new session. High score, the more likely it is that you can safely move.
- **Claude:** checkModel(message, current_model) -> runs the router model on a mid-session message and returns a suggested model if the router picks a different tier with enough confidence, otherwise nothing.\
- startOrchestration(task) -> 
    1. Choose orchestrator model
    2. Orc creates plan engineered for parallel work
    3. Orc uses createSubagent(chooseModel(task-from-orchestrator))

## Repo & environment

The link to the repo [capstone-token-manager](https://github.com/davistrash425-source/capstone-token-manager)

## Sprint Plan

1. Research, plan, create and train routing model( Davi and Claude )
2. Research, plan, create and train scoring model( Davi and Claude )
3. Create logic for router( mostly Claude and a little Davi )
4. Create logic for session monitor( mostly Claude and a little Davi )
5. Create logic for orchestrator( mostly Claude and a little Davi )

# Build

## Router Model

The router model will require multiple steps to complete this goal. The doc with the full status will be linked [here](build/BUILD-ROUTER-MODEL.md), but the following is the summary of this project:

**Research:**

**What architecture should I use?**
What models do I have to to make?
Embedding models?
Should the logistic regression model take in text or embeddings?
Should I use a small LLM? What should it do?
Should the LM give metadata?
What should the training data be?

**Plan**

Get training data
Train model
Test model

## Scoring Model

## Router Logic

## Session Monitor Logic

## Orchestrator Logic

# Yonatan Notes

- Is it too hard to create a logistic regression model that can output? Is it too hard to create a model that can understand text?
Yonatan: Yes, train it on embeddings
- Look into OpenAI embeddings