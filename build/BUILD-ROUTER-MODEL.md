# Plan

1. Create architecture options
2. Research options
3. Create prototypes for each option
4. Test and compare
5. Choose one option

## Architecture Research

The following are option for how the model will work. The main goal is that it will produce something like this:

```
"input":{
    "message": "Plan a development of a full web app"
    "role": "user"
    "models":[
        {
        "model": "claude-haiku-5-5"
        "tier": 1
        },
        {
        "model": "claude-sonnet-5-5"
        "tier": 2
        },
        {
        "model": "claude-opus-5-5"
        "tier": 3
        },
        {
        "model": "claude-fable-5-2"
        "tier": 4
        }
    ]
}
```
```
"output":{
    "tier": 3
    "model": "claude-opus-5-5"
    "confidence": 0.89 // 0-1
}
```

### Option 1 - Full logistic regression

---

This option only has one model that takes in text, tier options, interprets it, and returns a tier level.

That is all the input that the model gets.

``` python
def choose_model( input )
    return route_message(input)
```

This option has no embedding, no classification, just the logistic regression model. The real question is whether I will be able to create a reliable model that can interpret the text and output a accurate option.

I will also have to build the whole thing myself, which now that I'm thinking about it mean I basically have to train it to understand text. -> difficult

### Option 2 - Embedding model + Logistic Regression

---

### Option 3 - SLM + Logistic regression

---

### Option 4 - SLM Only

---

### Option 5 - SLM + Embedding + Logistic Regression

---

### Option 6 - Embedding only

--- 

### Option 7 - SLM Only