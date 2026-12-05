import unittest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException
from fastapi.testclient import TestClient
from tts_server import TTS, create_app


class NamedVoiceTests(unittest.TestCase):
    def setUp(self):
        self.tts = TTS.__new__(TTS)
        self.tts.voice_clone_prompt = {'default': True}
        self.tts.voice_prompts = {'peach': {'peach': True}, 'chuanchuan': {'chuanchuan': True}}
        self.tts.default_instruct = 'calm'
        self.tts.default_language = 'Auto'
        self.tts.chunk_size = 8
        self.tts.sample_rate = 24000
        self.tts.model = MagicMock()

    def test_selection_is_per_request_and_legacy_default_is_preserved(self):
        self.assertIs(self.tts.resolve_voice(None), self.tts.voice_clone_prompt)
        for name in ('peach', 'chuanchuan', 'peach'):
            self.tts.synthesize_batch('hello', 'Auto', 'calm', name)
            self.assertIs(self.tts.model.generate_voice_clone.call_args.kwargs['voice_clone_prompt'],
                          self.tts.voice_prompts[name])
            self.tts.model.generate_voice_clone_streaming.return_value = []
            list(self.tts.synthesize_segments('hello', 'Auto', 'calm', name))
            self.assertIs(self.tts.model.generate_voice_clone_streaming.call_args.kwargs['voice_clone_prompt'],
                          self.tts.voice_prompts[name])

    def test_unknown_names_fail_before_stream_or_gpu_lock(self):
        with patch('tts_server.TTS', return_value=self.tts):
            client = TestClient(create_app('', '', 4096, 8, None))
        self.assertEqual(client.get('/voices').json(), {'voices': ['peach', 'chuanchuan']})
        for route in ('/tts', '/tts/stream'):
            response = client.post(route, json={'text': 'hello', 'voice_name': '../private'})
            self.assertEqual(response.status_code, 422)
        self.tts.model.generate_voice_clone.assert_not_called()


if __name__ == '__main__':
    unittest.main()
