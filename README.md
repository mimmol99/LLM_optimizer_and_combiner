# LLM Multi Agent optimizer and combiner

Use of different LLM models to create a more complete,detailed and accurate answer.

One LLM model generates one or more optimized prompt each given as input to one or more different LLMs.

An other LLM model combines these answer in a final one.


![alt text](https://github.com/mimmol99/LLM_optimizer_and_combiner/blob/main/images/llm_multi_agents_optimizer_and_combiner.png?raw=True)


# Requirements

Python 3.11 or newer.

create a api_key.env file within the API_KEYS of the models you prefer to use.

then install necessary packages through pip:

```python 
pip install -r requirements.txt
```

# Usage  Example

run:

```python 
python3 main.py
```

and now insert your prompt as terminal input.

Otherwise run:

```python 
python3 gui.py
```

to use a simple tkinter window to graphically insert prompt and it shows in output the two answers, the original one and the improved one.

# Additional features

Is possible to perform self-refine and CoT.

# Future Features

Vision capacity
