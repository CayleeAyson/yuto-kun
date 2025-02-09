import asyncio

from yuto_kun import YutoKun
from voice_recorder import VoiceActivatedRecorder
from vtube_client import VTubeClient
from screen_capture import ScreenCapture

import logging
logger = logging.getLogger(__name__) 

##########################################################################################
# Main entry point
##########################################################################################
async def main():
    yuto_kun = YutoKun()
    vtube_client = VTubeClient("ws://localhost:8001")
    screen_capture = ScreenCapture()
    voice_recorder = VoiceActivatedRecorder()

        # Start up all the modules
    async with asyncio.TaskGroup() as tg:
        tg.create_task(yuto_kun.start())
        tg.create_task(vtube_client.authenticate_and_connect())
        tg.create_task(screen_capture.start())
        tg.create_task(voice_recorder.start())

        # Main loop
    async with asyncio.TaskGroup() as tg:
        tg.create_task(screen_capture.run())
        tg.create_task(voice_recorder.run())
            
        # Stop all the modules
    async with asyncio.TaskGroup() as tg:
        tg.create_task(yuto_kun.stop())
        tg.create_task(vtube_client.close_web_socket())
        tg.create_task(screen_capture.stop())
        tg.create_task(voice_recorder.stop())

if __name__ == "__main__":
    asyncio.run(main())