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
		self._logger.info("******** Starting TextCategorizer ********")
		self._nlp = spacy.load("en_core_web_sm")

		self._logger.info("Loading TextCatagorizer Models")
		ENTERSTATE_MODEL_FILEPATH = "./models/textcat_enterstate"
		RESPONSE_WORTH_MODEL_FILEPATH = "./models/textcat_response_worth"
		COMMAND_MODEL_FILEPATH = "./models/textcat_command"
		
			# Load the models asynchronously
		async with asyncio.TaskGroup() as tg:
			load_enterstate_task = tg.create_task(asyncio.to_thread(spacy.load, ENTERSTATE_MODEL_FILEPATH))
			load_response_task = tg.create_task(asyncio.to_thread(spacy.load, RESPONSE_WORTH_MODEL_FILEPATH))
			load_command_task = tg.create_task(asyncio.to_thread(spacy.load, COMMAND_MODEL_FILEPATH))

		self._enterstate_model = load_enterstate_task.result()
		self._response_worth_model = load_response_task.result()
		self._command_model = load_command_task.result()

		self._logger.info("Loaded TextCatagorizer Models")

	##########################################################################################
	# Uninitializes
	##########################################################################################
	async def stop(self):
		pass

	##########################################################################################
	# Runs the TextClassifer on a piece of text using an input trained model
	#  - model: name of the model (enterstate, response_worth, command)
	#  - text: the text to classify
	#  returns label, confidence level
	##########################################################################################
	def textcat(self, model: str, text: str):
		if model == "enterstate":
			doc = self._enterstate_model(text)
		elif model == "response_worth":
			doc = self._response_worth_model(text)
		elif model == "command":
			doc = self._command_model(text)
		else:
			self._logger.error(f"Invalid Model: {model}")
			return None

			# Return None intent and 0.0 confidence if no textcat component
		if "textcat" not in self._nlp_intent_model.pipe_names:
			self._logger.error(f"textcat component not found in model: {model}")
			return None, 0.0

			# Return None intent and 0.0 confidence if no categories are found
		catagories = doc.cats 
		if not catagories:
			self._logger.error(f"No categories found in in model: {model}")
			return None, 0.0

			# Get the intent with the highest probability, and it's confidence level
		category = max(catagories, key=catagories.get) 
		confidence = catagories[category]

		return category, confidence