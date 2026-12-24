
import cs336_basics.model, cs336_basics.data, cs336_basics.training

INPUT_DATA_PATH = "/Users/ada/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"

# vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
# # tokenizer = cs336_basics.tokenizer.Tokenizer(vocab, merges, special_tokens)

def training_together():
    # How you construct the model and initialize its parameters.
    # we need to initialize:
        # Tokenizer
        # TransformerLM, which contains
            # token embedding lays
            # transformer blocks
            # Norm and Linear output layers


    # How you prepare the fixed input/target batch.
    ## train the tokenizer
    ## use tokenizer to encode the raw input
    ## get samples using data_loading on encoded input
    
    # The order of operations in each training step.

    # 1. Clear gradients from the previous step.
    # 2. Run the model’s forward pass to obtain vocabulary scores (logits).
    # 3. Compute the scalar loss from those scores and the aligned targets.
    # 4. Backpropagate that loss to calculate gradients.
    # 5. Clip gradients.
    # 6. Update parameters with the optimizer.
    # The forward pass already returns the logits;

    
    # What you’ll measure to confirm learning.
    # we need to plot the loss vs iteration and we should expect seeing the decreasing loss
    # loss = cross_entropy(logits, targets)
