
from datasets import load_dataset
import os
import tqdm

def prepare_data():
    print("Loading TinyStories dataset (this may take a moment)...")
    try:
        # Load the dataset
        dataset = load_dataset("roneneldan/TinyStories", split="train")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    output_path = os.path.join('data', 'input.txt')
    
    # We will take a subset if it's too huge, but TinyStories V1 is ~4GB.
    # For training in 2 hours, we only need ~50MB - 100MB of text.
    # Let's take the first 50,000 stories.
    
    print("Writing stories to file...")
    with open(output_path, 'w', encoding='utf-8') as f:
        count = 0
        for example in tqdm.tqdm(dataset):
            text = example['text']
            f.write(text + "\n<|endoftext|>\n")
            count += 1
            if count >= 50000: # Limit to 50k stories for speed (approx 100MB)
                break
                
    print(f"Processed {count} stories. Saved to {output_path}")

if __name__ == "__main__":
    prepare_data()
