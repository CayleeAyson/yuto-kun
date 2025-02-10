import spacy
import random
import sys
from spacy.training import Example

##########################################################################################
# Train intent detector
##########################################################################################
def train_spacy_intent_detector(train_data, output_path=None, n_iter=20, model_name="intent_detector_model"):

	# Load a pre-trained model (faster training, may need less data)
	if "en_core_web_sm" in spacy.util.get_installed_models():
		nlp = spacy.load("en_core_web_sm")
		print("Loaded 'en_core_web_sm' model.")
	else:
		nlp = spacy.blank("en") # Create a blank English model (train from scratch, needs more data)
		print("Created blank 'en' model.")

		# Add TextCategorizer pipe if it doesn't exist
	if "textcat" not in nlp.pipe_names:
		textcat = nlp.add_pipe("textcat")
		print("Added 'textcat' pipeline component.")
	else:
		textcat = nlp.get_pipe("textcat") # Get existing TextCategorizer
		print("Using existing 'textcat' pipeline component.")

		# Get unique intent labels from training data and add them to the TextCategorizer
	intent_labels = set()
	for _, annotations in train_data:
		for label in annotations.get("cats").keys():
			intent_labels.add(label)
	for label in intent_labels:
		if label not in textcat.labels: # Add label only if it's new
			textcat.add_label(label)
			print(f"Added intent label: {label}")

		# Train the TextCategorizer
	other_pipes = [pipe for pipe in nlp.pipe_names if pipe != "textcat"] # Disable other pipeline components
	optimizer = nlp.initialize() # Initialize optimizer outside with block

	with nlp.disable_pipes(*other_pipes):  # only train textcat
		print("Training the intent detection model...")
		for i in range(n_iter):
			random.shuffle(train_data) # Shuffle training data each iteration
			losses = {}
			batches = spacy.util.minibatch(train_data, size=8) # Create minibatches for efficiency
			for batch in batches:
				examples = []  # Create an empty list to hold Example objects
				for text, annotations in batch:
					doc = nlp.make_doc(text)  # Create Doc object
					example = Example.from_dict(doc, annotations) # Create Example
					examples.append(example) # Add to examples list

				nlp.update(examples, sgd=optimizer, drop=0.2, losses=losses) # Update with examples list
			print(f"Iteration {i+1}, Losses: {losses}")

	if output_path: # Save the trained model if output path is provided
		nlp.to_disk(output_path)
		print(f"Trained intent detection model saved to '{output_path}'")

	return nlp

##########################################################################################
# Main entry point
#  - Training data needs to be in the format: "data \t label \n"
##########################################################################################
if __name__ == "__main__":
	if len(sys.argv) == 1:
		input_filepath = "./training_data/intent_training_data.txt"
		output_filepath = "./models/intent_detection_model"

		# Make sure we have correct number of arguments
	elif len(sys.argv) != 3:
		print(f"Error: Incorrect number of arguments")
		sys.exit(1)
	else:
		input_filepath = sys.argv[1]
		output_filepath = sys.argv[2]

	training_data = []
	intent_labels = ["TALK_TO_YUTO", 
				  	 "TALK_TO_CHAT", 
					 "TALK_IN_GENERAL", 
					 "COMMAND_DESCRIBE_SCREEN", 
					 "COMMAND_DESCRIBE_MOUSE"]

	sentence_separator = " "
		# Read data
	try:
		with open(input_filepath, 'r', encoding='utf-8') as file:
			for line_number, line in enumerate(file, 1):
				line = line.strip()
				if not line or line.startswith("#"):
					continue

				parts = line.split('\t')
				if len(parts) != 3: # Expect 3 parts now: prev_sentence, current_sentence, label
					print(f"Warning (Line {line_number}): Skipping line due to incorrect format (expected 3 parts: prev_sentence\\tcurrent_sentence\\tlabel): '{line}'")
					continue

				prev_sentence, current_sentence, label = parts[0], parts[1], parts[2]

					# Concatenate previous and current sentences to create context window text
				context_text = sentence_separator.join([prev_sentence, current_sentence]).strip() # Join and strip whitespace

				if label not in intent_labels:
					print(f"Warning (Line {line_number}): Invalid intent label '{label}'. Skipping line. Allowed labels: {intent_labels}")
					continue

				cats_annotation = {"cats": {}}
				for intent_label in intent_labels:
					cats_annotation["cats"][intent_label] = 1.0 if intent_label == label else 0.0

				training_data.append((context_text, cats_annotation)) # Use context_text as the text input


	except FileNotFoundError:
		print(f"Error: File not found at {input_filepath}")
		sys.exit(1)

	import pathlib
	output_path = pathlib.Path(output_filepath)

		# Train the model
	trained_nlp_model = train_spacy_intent_detector(training_data, output_path=output_path, n_iter=25) # Train for 25 iterations

'''
	print("\n--- Example Predictions after Training ---")
		# Example sentences to test after training
	test_sentences = [
		"AI-chan, what's your opinion?",
		"Hello chat!",
		"Let me think...",
		"Describe scene now.",
		"Hey viewers, welcome!",
	]

	for sentence in test_sentences:
		doc = trained_nlp_model(sentence)
		predicted_intent = max(doc.cats, key=doc.cats.get)
		confidence = doc.cats[predicted_intent]
		print(f"Sentence: '{sentence}' - Predicted Intent: {predicted_intent}, Confidence: {confidence:.4f}")
		'''