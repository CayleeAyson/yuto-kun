##### [TODO]
# Figure out error handling for all the async stuff, cause it'll cause issues if
# tasks fail while the event loop moves on
#########################################################################################
import asyncio
import websockets
import json
from enum import Enum
import helpers
from PIL import Image, ImageDraw, ImageFont
import io
import base64
##########################################################################################
# VTube Studio API:
#   https://github.com/DenchiSoft/VTubeStudio?tab=readme-ov-file#event-api
##########################################################################################

##### [NOTE]
# There are no private methods in python, but apparently it's convention to prefix
# the name with an underscore to indicate that it's intended to be private
##########################################################################################

##########################################################################################
# VTube Studio Client
#  - Manages the websocket for VTube Studio
#  - Handles VTuber animations
##########################################################################################
class VTubeClient:
	def __init__(self, uri):
		self._uri = uri
		self._web_socket = None
		self._auth_token = None
		self._current_expression = None
		
		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	# Define expression states here:
	##########################################################################################
	"""
		self._expression_states = {
			"neutral": 
		}
	"""

	##########################################################################################
	# Creates a websocket and connects to VTube Studio
	##########################################################################################
	@helpers.log_start
	async def authenticate_and_connect(self):
		self._logger.info("Connecting to websocket...")
		try:
			self._web_socket = await websockets.connect(self._uri)
		except Exception as e:
			self._logger.critical(f"Error while connecting to websocket: {e}")
			raise
		self._logger.info("Connected to websocket successfully")
		
		self._logger.info("Awaiting auth token...")
			# Request auth token
		auth_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "AuthenticationTokenRequest",
			"data": {
				"pluginName": "yuto-kun-gpt",
				"pluginDeveloper": "twilli"
			}
		}
		try:
			await self._web_socket.send(json.dumps(auth_request))
		except Exception as e:
			self._logger.critical(f"Error while sending auth request to websocket: {e}")
			raise

			# Receive the auth token
		auth_response = await self._web_socket.recv()
		auth_data = json.loads(auth_response)
		self._logger.info("Received auth token!")

			# Get the auth token from the response
		self._auth_token = auth_data.get("data").get("authenticationToken")

			# Send a connection request using the token        
		self._logger.info(f"Sending connection request with auth token...")
		connect_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "AuthenticationRequest",
			"data": {
				"pluginName": "yuto-kun-gpt",
				"pluginDeveloper": "twilli",
				"authenticationToken": self._auth_token
			}
		}
		try:
			await self._web_socket.send(json.dumps(connect_request))
		except Exception as e:
			self._logger.critical(f"Error while sending connection request: {e}")
			raise

			# Receive the response
		connect_response = await self._web_socket.recv()
		self._logger.debug(json.loads(connect_response))
		self._logger.info(f"Connection request accepted!")

			# Request permission to load custom images
		self._logger.info(f"Requesting permission to load custom images...")
		request_permission = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"requestID": "SomeID",
			"messageType": "PermissionRequest",
			"data": {
				"requestedPermission": "LoadCustomImagesAsItems"
			}
		}

		await self._web_socket.send(json.dumps(request_permission))
		permission_response = await self._web_socket.recv()
		self._logger.debug(json.loads(permission_response))
		self._logger.info(f"Connection request accepted!")

	##########################################################################################
	# Closes websocket.
	##########################################################################################
	@helpers.log_stop
	async def close_web_socket(self):
		self._logger.info("Closing websocket...")

		if self._web_socket:
			await self._web_socket.close()
			self._web_socket = None
			self._logger.info("Websocket closed!")
		else:
			self._logger.info("No websocket to close!")

	##########################################################################################
	# Get all expression states
	##########################################################################################
	async def get_all_expression_states(self):
		request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "ExpressionStateRequest",
			"data": {
				"details": True
			}
		}
		await self._web_socket.send(json.dumps(request))
		
		response = await self._web_socket.recv()
		print(json.loads(response))


	##########################################################################################
	# Get all expression states
	##########################################################################################
	async def create_subtitles(self, text):
		unload_request ={
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"requestID": "SomeID",
			"messageType": "ItemUnloadRequest",
				"data": {
				"unloadAllInScene": False,
				"unloadAllLoadedByThisPlugin": True,
				"allowUnloadingItemsLoadedByUserOrOtherPlugins": True
				}
		}
		await self._web_socket.send(json.dumps(unload_request))
		response = await self._web_socket.recv()
		print(json.loads(response))
			# Create subtitle image
		image = Image.new("RGBA", (500, 200), (0, 0, 0, 0))
		draw = ImageDraw.Draw(image)
		font = ImageFont.truetype("./res/Atma/Atma-Regular.ttf", 50)
		bbox = draw.textbbox((0, 0), text, font=font)
		text_width = bbox[2] - bbox[0]
		text_height = bbox[3] - bbox[1]
		x = (500 - text_width) / 2
		y = (200 - text_height) / 2

			# Draw the text with outline
		draw.text(
			(x, y),
			text,
			font=font,
			fill="white",
			stroke_width=4,
			stroke_fill="black" 
		)

			# Save image to a byte buffer
		img_byte_arr = io.BytesIO()
		image.save(img_byte_arr, format='PNG')
		img_byte_arr = img_byte_arr.getvalue()
		image.show()
		# Encode to base64
		base64_encoded_image = base64.b64encode(img_byte_arr).decode('utf-8')
		load_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"requestID": "SomeID",
			"messageType": "ItemLoadRequest",
			"data": {
				"fileName": "some-item-name.png",
				"positionX": 0,
				"positionY": 0,
				"size": 0.55,
				"rotation": 0,
				"fadeTime": 0.5,
				"order": 4,
				"failIfOrderTaken": False,
				"smoothing": 0,
				"censored": False,
				"flipped": False,
				"locked": False,
				"unloadWhenPluginDisconnects": True,
				"customDataBase64": base64_encoded_image,
				"customDataAskUserFirst": False,
				"customDataSkipAskingUserIfWhitelisted": True,
				"customDataAskTimer": -1,
			}
		}

		await self._web_socket.send(json.dumps(load_request))
		response = await self._web_socket.recv()
		print(json.loads(response))

##########################################################################################
# Main test driver
##########################################################################################
async def main():
	URI = "ws://localhost:8001" # Default VTube Studio WebSocket address
	vtube_client = VTubeClient(URI)
	await vtube_client.authenticate_and_connect()
	await vtube_client.create_subtitles("hello world")
	await asyncio.sleep(10)
	await vtube_client.close_web_socket()

##### [NOTE]
# Runs this code if we start the program from this file
##########################################################################################
if __name__ == "__main__":
	asyncio.run(main())