# TP04 – Reinforcement Learning for LLMs (GRPO on MBPP)

**Course:** ING5 GenAI 2026/2027 – University Kasdi Merbah, Ouargla  
**Authors:** Chahra & Dikra

## 1. Task
Given a natural-language description of a function ("Write a function that returns the largest
number in a list"), the model writes the Python function. We train
`Qwen/Qwen2.5-Coder-0.5B-Instruct` (LoRA, r=16) with **GRPO** (TRL) on **MBPP**.

* Dataset: MBPP (`google-research-datasets/mbpp`, config `full`) – **train 374 / validation 90 / test 500** (official disjoint splits).
* Reward (unchanged, as required): `passed_unit_tests / total_unit_tests`, the generated code is executed in a subprocess with a time limit (`src/reward.py`).
* Hyper-parameters were chosen on the validation set (one hyper-parameter changed at a time); the test set was evaluated **once**.

## 2. Results (test set, 500 problems, greedy decoding)
| Metric | Before (base model) | After (GRPO) |
|---|---|---|
| Mean reward (avg fraction of tests passed) | 0.381 | 0.405 |
| Pass rate (all tests passed) | 0.320 | 0.346 |
| Syntactically valid code | 1.000 | 0.996 |
| Number of test problems | 500 | 500 |


Reward curve: `results/reward_curve.png` · Before/after: `results/before_after.png`

### Experiment log (validation set)
| run                    | changed_param   |   learning_rate |   beta |   num_generations |   max_steps |   train_reward_last10 |   val_mean_reward |   val_full_pass_rate |   minutes |
|:-----------------------|:----------------|----------------:|-------:|------------------:|------------:|----------------------:|------------------:|---------------------:|----------:|
| baseline_untrained     | -               |             nan | nan    |               nan |           0 |               nan     |             0.415 |                0.367 |       0   |
| ref_lr2e-5_beta0.04_G8 | reference       |               0 |   0.04 |                 8 |          30 |                 0.324 |             0.448 |                0.4   |      17.4 |
| lr_5e-6                | learning_rate   |               0 |   0.04 |                 8 |          30 |                 0.305 |             0.441 |                0.389 |      18.3 |
| lr_5e-5                | learning_rate   |               0 |   0.04 |                 8 |          30 |                 0.356 |             0.444 |                0.4   |      17   |
| G_4                    | num_generations |               0 |   0.04 |                 4 |          30 |                 0.296 |             0.411 |                0.356 |      16.3 |
| beta_0.1               | beta            |               0 |   0.1  |                 8 |          30 |                 0.283 |             0.448 |                0.4   |      17.4 |

Best setup: **lr=2e-05, beta=0.04, num_generations=8, 120 steps**

## 3. Five examples (including failures)
### Example 1 (FAIL, 0/3 tests)

**Task 317:** Write a function to reflect the modified run-length encoding from a list.

**Generated code:**
```python
def modified_encode(alist):
    # Initialize an empty list to store the encoded characters
    encoded_list = []
    
    # Iterate over the input list
    for char in alist:
        # If the character is not the first one, append the count of consecutive occurrences
        if char != alist[0]:
            encoded_list.append(str(count))
            count = 1
        else:
            count += 1
    
    # Append the last count of the last character
    encoded_list.append(str(count))
    
    return encoded_list

# Example usage:
input_list = ['a', 'b', 'c', 'a', 'd']
output_list = modified_encode(input_list)
print(output_list)  # Output: ['2a', '3b', '4c', '5a', '6d']
```
**Tests:** `assert modified_encode([1,1,2,3,4,4,5,1])==[[2, 1], 2, 3, [2, 4], 5, 1]` ...

**Error:** `UnboundLocalError: cannot access local variable 'count' where it is not associated with a value`

### Example 2 (FAIL, 1/3 tests)

**Task 347:** Write a python function to count the number of squares in a rectangle.

**Generated code:**
```python
def count_Squares(m, n):
    """
    Count the number of squares in a rectangle.

    Parameters:
    m (int): The number of rows in the rectangle.
    n (int): The number of columns in the rectangle.

    Returns:
    int: The total number of squares in the rectangle.
    """
    return m * n
```
**Tests:** `assert count_Squares(4,3) == 20` ...

**Error:** `AssertionError: AssertionError`

### Example 3 (PASS, 3/3 tests)

**Task 104:** Write a function to sort each sublist of strings in a given list of lists using lambda function.

**Generated code:**
```python
def sort_sublists(input_list):
    # Use a list comprehension to sort each sublist of strings
    return [sorted(sublist) for sublist in input_list]
```
**Tests:** `assert sort_sublists((["green", "orange"], ["black", "white"], ["white", "black", "orange"]))==[['green', 'orange'], ['black', 'white'], ['black', 'orange', 'white']]` ...

### Example 4 (PASS, 3/3 tests)

**Task 201:** Write a python function to check whether the elements in a list are same or not.

**Generated code:**
```python
def chkList(lst):
    # Check if all elements in the list are the same
    return all(x == lst[0] for x in lst)
```
**Tests:** `assert chkList(['one','one','one']) == True` ...

### Example 5 (PASS, 3/3 tests)

**Task 472:** Write a python function to check whether the given list contains consecutive numbers or not.

**Generated code:**
```python
def check_Consecutive(l):
    # Check if the list is empty
    if not l:
        return False
    
    # Iterate through the list and compare each element with the next one
    for i in range(len(l) - 1):
        if l[i] + 1 != l[i + 1]:
            return False
    
    return True
```
**Tests:** `assert check_Consecutive([1,2,3,4,5]) == True` ...



## 4. Links
* 🤗 Model on the Hugging Face Hub: https://huggingface.co/chahrazad-fntic/qwen2.5-coder-0.5b-mbpp-grpo
* 🎬 Live app / demo video: demo_video.mp4

## 5. How to run
```bash
git clone https://github.com/YOUR_USER/TP04_RL_LLM && cd TP04_RL_LLM
pip install -r requirements.txt
export MODEL_ID=chahrazad-fntic/qwen2.5-coder-0.5b-mbpp-grpo        # your trained model on the Hub
streamlit run app/app.py
```
Reproduce training: open `notebooks/TP04_GRPO_MBPP.ipynb` in Google Colab (free T4 GPU) and
run all cells (`requirements-train.txt`).

## 6. Honest notes / limitations
- The sweep runs used only 30 GRPO steps and 90 validation problems, so differences between runs can be within noise.
- The final run used 120 steps with a 0.5B model on a free GPU; change in mean test reward: +0.024.
- Greedy decoding; the reward only checks the given unit tests (it does not measure code quality or generalisation beyond them).
- Failures are shown in the examples above; typical causes: wrong logic or misunderstanding of an ambiguous description.

No paid API or online generation service is used anywhere: all answers come from the model trained by us.
