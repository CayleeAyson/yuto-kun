import os
import spacy
import asyncio
import helpers
import re

##########################################################################################
# Analyizes and modifies text
##########################################################################################
class TextAnalysis:
	def __init__(self):
		self._nlp: spacy.language.Language = None

		self._enterstate_model = None
		self._response_worth_model = None
		self._command_model = None

		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	##########################################################################################
	# Initializes
	##########################################################################################
	@helpers.log_start
	async def start(self):
		if "en_core_web_sm" in spacy.util.get_installed_models():
			if self._nlp is None:
				self._nlp = await asyncio.to_thread(spacy.load, "en_core_web_sm")
				self._logger.info("Loaded 'en_core_web_sm' model.")
			else:
				self._logger.info("Already loaded 'en_core_web_sm' model.")
		else:
			self._logger.critical("Missing SpaCy Model!")
			exit(-1)

		self._logger.info("Loading TextCatagorizer Models")
		ENTERSTATE_MODEL_FILEPATH = "./models/textcat_enterstate/"
		RESPONSE_WORTH_MODEL_FILEPATH = "./models/textcat_response_worth/"
		COMMAND_MODEL_FILEPATH = "./models/textcat_command/"

		try:
			async with asyncio.TaskGroup() as tg:
				load_enterstate_task = tg.create_task(asyncio.to_thread(spacy.load, ENTERSTATE_MODEL_FILEPATH))
				load_response_task = tg.create_task(asyncio.to_thread(spacy.load, RESPONSE_WORTH_MODEL_FILEPATH))
				load_command_task = tg.create_task(asyncio.to_thread(spacy.load, COMMAND_MODEL_FILEPATH))

		except ExceptionGroup as e:
			self._logger.error(f"Error loading textcat models: {e}")

		self._enterstate_model = load_enterstate_task.result()
		self._response_worth_model = load_response_task.result()
		self._command_model = load_command_task.result()

	##########################################################################################
	# Uninitializes
	##########################################################################################
	@helpers.log_stop
	async def stop(self):
		self._nlp = None

		self._enterstate_model = None
		self._response_worth_model = None
		self._command_model = None

	##########################################################################################
	# Identifies the subject of a sentence
	##########################################################################################
	def identify_subject(self, sentence, context_history):
		doc = self._nlp(sentence)
		subject = "Unknown" # Default

		# 1. Dependency Parsing
		for token in doc:
			if token.dep_ in ("nsubj", "csubj"):
				subject = token.text
				return subject # Found a direct subject, good start

		# 2. Pronoun Resolution and Context (Simplified - needs more robust implementation)
		if subject == "Unknown": # No direct subject found, check for pronouns
			for token in doc:
				if token.pos_ == "PRON": # Pronoun found
					# **Simplified Pronoun Resolution - Replace with a proper library **
					if token.text.lower() in ("it", "he", "she", "they"):
						# Look back in chat history for potential referents (very basic example)
						if context_history:
							last_message = context_history[-1]
							last_doc = self._nlp(last_message['text']) # Analyze last message
							for last_token in last_doc:
								if last_token.pos_ in ("NOUN", "PROPN"): # Naive - find nouns in last message
									subject = f"Referring to something in the last message, possibly '{last_token.text}'"
									return subject # Very basic, improve with coreference library

		# 3. Further contextual analysis (Topic tracking, event history - add here)

		return subject

	##########################################################################################
	# Replaces the pronouns in the sentence with the subjet
	# Notes on POS tagging and dependency parse trees:
	#   - Some sentences can be ambiguous and have different parse trees, but NLP models
	#     pick the most probable one. 
	# 		(Example: "I saw the man with the telescope" - who has the telescope, me or the man?)
	# https://en.wikipedia.org/wiki/Parse_tree#:~:text=for%20this%20relationship.-,Dependency%2Dbased%20parse%20trees,-%5Bedit%5D
	##########################################################################################
	def replace_pronouns_with_subject(self, sentence, subject_name):
		doc = self._nlp(sentence)

		reformed_tokens = []
		for token in doc:
			reformed_tokens.append(token.text)

		i = 0
		while i < len(doc):
			token = doc[i]
			original_text = token.text
			modified_text = original_text
			
				# Replace subject with pronoun
			if token.lower_ in ["your", "you", "she", "he", "her", "his", "it", "its", "it's"]:
				pronoun = token.text
				if token.lower_ in ["your", "her", "his", "its"]:
					modified_text = f"{subject_name}'s"
				elif token.lower_ in ["you", "she", "he", "it"]:
					modified_text = subject_name
				elif token.lower_ == "it's":
					modified_text = f"{subject_name} is"

					# Verb conjugation
				verb_token_to_conjugate = None

					# Iterate through the parent token's children
				for child in token.head.children: # token.head gets the parent token
					if child.dep_ == "aux" or child.dep_ == "auxpass": # Check if the child is an auxilary verb
						verb_token_to_conjugate = child # Found auxiliary verb
						break # Stop after finding first aux

					# Auxiliary verb found
				if verb_token_to_conjugate is not None: 
					verb_lemma = verb_token_to_conjugate.lemma_
					print(f"Debug: Pronoun='{pronoun}', Auxiliary Verb='{verb_token_to_conjugate.text}', Lemma='{verb_lemma}'") # DEBUG

						# If the lemmatized version of the word is "be", "have", or "do"
						# These are the only auxiliary verbs that really change based on the subject.
						# Other ones such as, "can", "will", don't usually change based on the subject.
						# 	Example:  "Can you swim?" -> "Can Yuto-kun swim?" 
						# There are other verbs that we don't currently handle:
						# 	Example:  "You run fast." -> "Yuto-kun runs fast
					if verb_lemma in ["be", "have", "do"]: 
						if subject_name not in ["I", "we", "you", "they"]: 
							verb_index_to_modify = -1
							for index_v, tok_v in enumerate(doc):
								if tok_v.i == verb_token_to_conjugate.i: # Find the index of that word
									verb_index_to_modify = index_v
									break

								# If we found a verb, lets conjugate it
							if verb_index_to_modify != -1:
								original_verb_text = reformed_tokens[verb_index_to_modify]

									# If we found a "be" verb
								if verb_lemma == "be":
									if original_verb_text is not None and original_verb_text.lower() in ["are", "were", "aren't", "weren't"]:
										conjugated_verb = ""
										if original_verb_text.lower() in ["aren't", "weren't"]:
											conjugated_verb = "isn't" if original_verb_text.lower() == "aren't" else "wasn't"
										else:
											conjugated_verb = "is" if original_verb_text.lower() == "are" else "was"
										reformed_tokens[verb_index_to_modify] = conjugated_verb
										print(f"Debug: Conjugated verb='{conjugated_verb}'")
									
									# If we found a "have" verb
								elif verb_lemma == "have":
									if original_verb_text is not None and original_verb_text.lower() == "have":
										conjugated_verb = "has"
										reformed_tokens[verb_index_to_modify] = conjugated_verb
										print(f"Debug: Conjugated verb='{conjugated_verb}'")

									# If we found a "do" verb
								elif verb_lemma == "do":
									if original_verb_text is not None and original_verb_text.lower() == "do":
										conjugated_verb = "does"
										reformed_tokens[verb_index_to_modify] = conjugated_verb
										print(f"Debug: Conjugated verb='{conjugated_verb}'")

				reformed_tokens[i] = modified_text
			i += 1

		reformed_sentence = " ".join([tok for tok in reformed_tokens if tok is not None])
		return reformed_sentence

	##########################################################################################
	# Runs the TextClassifer on a piece of text using an input trained model
	#  - model_name: name of the model (enterstate, response_worth, command)
	#  - text: the text to classify
	#  returns label, confidence level
	##########################################################################################
	async def textcat(self, model_name: str, text: str):
		if model_name == "enterstate":
			self._logger.debug("Running enterstate text categorizer...")
			model = self._enterstate_model
			
		elif model_name == "response_worth":
			model = self._response_worth_model
			self._logger.debug("Running response_worth text categorizer...")

		elif model_name == "command":
			model = self._command_model
			self._logger.debug("Running command text categorizer...")
			
		else:
			self._logger.error(f"Invalid Model: {model_name}")
			return None

		text = text.strip()
		doc = model(text)

		# Return None intent and 0.0 confidence if no textcat component
		if "textcat" not in model.pipe_names:
			self._logger.error(f"textcat component not found in model: {model_name}. Pipeline components: {model.pipe_names}")
			return None, 0.0

		# Return None intent and 0.0 confidence if no categories are found
		categories = doc.cats 
		if not categories:
			self._logger.error(f"No categories found in model: {model_name}")
			return None, 0.0

		# Get the intent with the highest probability, and its confidence level
		category = max(categories, key=categories.get) 
		confidence = categories[category]

		return category, confidence
	
##########################################################################################
# Test functions
##########################################################################################
def test_pronoun_replacement(text_analysis: TextAnalysis):
	sentences = [
		"What's your favorite game?",
		"What is your favorite color?",
		"How old are you?",
		"Where do you live?",
		"What do you like to do for fun?",
		"Are you streaming later?",
		"Were you playing Valorant yesterday?",
		"What are you planning to do today?",
		"Do you enjoy playing Minecraft?",
		"Who created you?",
		"When were you born?",
		"Aren't you streaming now?",
		"Don't you like horror games?",
		"Have you played this game before?",
		"You are informed.",
		"You aren't very informed about the game."
	]
	
	for sentence in sentences:
		result = text_analysis.replace_pronouns_with_subject(sentence, "Yuto-kun")
		print(f"Replaced '{sentence}' with '{result}'")

async def main():
	text_analysis = TextAnalysis()
	await text_analysis.start()
	test_pronoun_replacement(text_analysis)
	await text_analysis.stop()

if __name__ == "__main__":
	asyncio.run(main())