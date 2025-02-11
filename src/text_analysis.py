import asyncio
import spacy

import helpers

##########################################################################################
# Uses various methods, primarilytextcat models to classify the intent of text
##########################################################################################
class TextCategorizer:
	def __init__(self):
		self._nlp = None

		self._enterstate_model = None
		self._response_worth_model = None
		self._command_model = None

		self._logger = helpers.init_logger(__name__)

	##########################################################################################
	# Initializes
	##########################################################################################
	async def start(self):
		self._logger.info("*** Starting TextCategorizer ***")
		
		if "en_core_web_sm" in spacy.util.get_installed_models():
			self._nlp = await asyncio.to_thread(spacy.load, "en_core_web_sm")
			self._logger.info("Loaded 'en_core_web_sm' model.")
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

		print(f"Base nlp pipeline components: {self._nlp.pipe_names}")
		print(f"Enterstate model pipeline components: {self._enterstate_model.pipe_names}")
		print(f"Response worth model pipeline components: {self._response_worth_model.pipe_names}")
		print(f"Command model pipeline components: {self._command_model.pipe_names}")

		self._logger.info("Loaded TextCatagorizer Models")
		self._logger.info("*** Started TextCategorizer ***")

	##########################################################################################
	# Uninitializes
	##########################################################################################
	async def stop(self):
		pass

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