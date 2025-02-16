import os
import spacy
import asyncio
import helpers
import re

##########################################################################################
# Analyizes and modifies text
##########################################################################################
class TextAnalysis:
	__instance = None
	def __new__(cls, *args, **kwargs):
		if cls.__instance is None:
			cls.__instance = super().__new__(cls)
		return cls.__instance
	
	def __init__(self):
		self._nlp = None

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
	##########################################################################################
	def reform_sentence_on_subject(self, sentence, subject):
		reformed_sentence = sentence

		reformed_sentence = re.sub(r"\bhave\b", "has", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bwere\b", "was", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bweren't\b", "wasn't", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bare\b", "is", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\baren't\b", "isn't", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bdo\b", "does", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bdon't\b", "doesn't", reformed_sentence, flags=re.IGNORECASE)

		reformed_sentence = re.sub(r"\byour\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\byou\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bshe\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bhe\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bher\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bhis\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bit\b", f"{subject}", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bits\b", f"{subject}'s", reformed_sentence, flags=re.IGNORECASE)
		reformed_sentence = re.sub(r"\bit's\b", f"{subject} is", reformed_sentence, flags=re.IGNORECASE)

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