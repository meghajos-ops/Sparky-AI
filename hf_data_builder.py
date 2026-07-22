from datasets import load_dataset

print("🛜 Connecting to HuggingFace...")
dataset = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")

# THE POISON LIST: If a row has these words, we throw it in the trash.
bad_words = [
    'requests', 'bs4', 'beautifulsoup', 'os.', 'json', 'urllib', 'sys',
    'flask', 'django', 're.', 'file', 'open(', 'class ', '__init__',
    '@', 'api', 'http', 'password', 'pandas', 'numpy'
]

print("🧹 Scrubbing the data... Building the Sniper Dataset...")
output_file = "instruction_data.txt"
kept_rows = 0

with open(output_file, 'w', encoding='utf-8') as f:
    for row in dataset:
        instruction = row['instruction'].strip()
        context = row['input'].strip()

        # --- THE FIX: DEEP CLEANING THE AI OUTPUT ---
        raw_output = row['output']
        # 1. Split into lines and strip trailing spaces from EACH line
        clean_lines = [line.rstrip() for line in raw_output.split('\n')]
        # 2. Rejoin, dropping completely empty lines that confuse small models
        output = '\n'.join([line for line in clean_lines if line])

        # Combine all text to check for poison words
        full_text = (instruction + " " + context + " " + output).lower()

        # 1. Trash it if it contains advanced web/system topics
        if any(bad in full_text for bad in bad_words):
            continue

        # 2. Relaxed Length Filter: Bumped to 650 to get more data and fight overfitting!
        if len(full_text) > 650:
            continue

        # If it survived the filters, it's clean, simple logic! Add it.
        if context:
            user_prompt = f"{instruction}\n{context}"
        else:
            user_prompt = instruction

        # Lock the <|END|> token immediately after the last character of code
        formatted_chunk = f"[USER]\n{user_prompt}\n[AI]\n{output}\n<|END|>\n\n"
        f.write(formatted_chunk)
        kept_rows += 1

print(f"🎉 Sniper Dataset built! Kept {kept_rows} clean examples.")