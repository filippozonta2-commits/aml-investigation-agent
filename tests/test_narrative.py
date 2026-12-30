import unittest
from unittest.mock import Mock, patch
from aml.agent.narrative import generate, SECTIONS
from aml.agent.planner import Chat


class Narrative(unittest.TestCase):
    def setUp(self):
        self.chat = Mock()
        self.draft = {s:dict(text="Verify the payment purpose.",refs=["profile.1"]) for s in SECTIONS}
        self.draft["advice"] = "Further investigation required"
        self.chat.request.side_effect = [("submit",self.draft),("verify",{"accept":True})]

    def render(self):
        return generate(self.chat,{},{"profile":["Payment purpose unknown."]},"profile",["incoming"])

    def test_valid(self):
        self.assertIn("[profile.1]",self.render())

    def test_reference(self):
        self.draft["risk"]["refs"] = ["unknown"]
        self.assertRaises(ValueError,self.render)

    def test_no_invented_amount(self):
        self.draft["risk"]["text"] = "Sent GBP 500"
        self.assertRaises(ValueError,self.render)

    def test_no_early_closure(self):
        self.draft["advice"] = "Recommend closure"
        self.assertRaises(ValueError,self.render)

    def test_rejected(self):
        self.chat.request.side_effect = [("submit",self.draft),("verify",{"accept":False})]
        self.assertRaises(ValueError,self.render)

    @patch.dict("os.environ",OPENAI_API_KEY="fake")
    @patch("http.client.HTTPSConnection")
    def test_usage(self,client):
        response = client.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"usage":{"prompt_tokens":1000,"completion_tokens":100},"choices":[{"message":{"tool_calls":[{"function":{"name":"profile","arguments":"{}"}}]}}]}'
        chat = Chat("openai","mock",1,[.4,1.6])
        chat({}, {}, [])
        self.assertAlmostEqual(chat.usage[0]["estimated_usd"],.00056)

    def test_redacted_diagnostic(self):
        self.chat.request.side_effect = ValueError("Provider HTTP 403. private material")
        with self.assertRaisesRegex(ValueError,"^generation / HTTP 403$"):
            self.render()

    def test_verification_budget(self):
        self.chat.request.side_effect = [("submit",self.draft),ValueError("Estimated spend limit reached")]
        with self.assertRaisesRegex(ValueError,"verification / budget"):
            self.render()

    def test_verdict_requires_boolean(self):
        self.chat.request.side_effect = [("submit",self.draft),("verify",{"accept":1})]
        with self.assertRaisesRegex(ValueError,"invalid verdict"):
            self.render()

    def test_reference_reason(self):
        self.draft["risk"]["refs"] = ["missing"]
        with self.assertRaisesRegex(ValueError,"risk / missing"):
            self.render()
