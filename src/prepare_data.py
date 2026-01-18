
from datasets import load_dataset
import os



def prepare_data():
    print("Loading Alpaca dataset...")
    try:
        # tatsu-lab/alpaca is usually safe and parquet/json based
        dataset = load_dataset('tatsu-lab/alpaca')
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    # Alpaca only has 'train' split usually
    split = 'train'
    
    output_path = os.path.join('data', 'input.txt')
    
    with open(output_path, 'w', encoding='utf-8') as f:
        count = 0
        if split in dataset:
            for example in dataset[split]:
                # Alpaca: instruction, input, output
                instruction = example.get('instruction', '').strip()
                inp = example.get('input', '').strip()
                output = example.get('output', '').strip()
                
                # If input exists, append it to instruction
                if inp:
                    full_prompt = f"{instruction}\n{inp}"
                else:
                    full_prompt = instruction
                


                # Filter for very short examples to ensure high quality for small model
                # 150 chars is about 1-2 sentences.
                if len(full_prompt) + len(output) > 150:
                    continue

                f.write(f"User: {full_prompt}\nBot: {output}\n")
                count += 1
                
    print(f"Processed {count} dialogues. Saved to {output_path}")

    # Also append our custom conversation multiple times to ensure it learns basics
    custom_path = os.path.join('data', 'conversation.txt')
    if os.path.exists(custom_path):
        with open(custom_path, 'r') as cf:
            custom_data = cf.read()
        
        # boosting it significantly so it learns the "Hi" -> "Hello" pattern perfectly
        with open(output_path, 'a') as f:
            for _ in range(100):
                f.write("\n" + custom_data)
        print("Appended custom conversation data (100x boosted).")

if __name__ == "__main__":
    prepare_data()
