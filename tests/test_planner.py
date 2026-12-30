import json
import os
import unittest
from unittest.mock import patch

from aml.agent.planner import Chat, plan


class Planner(unittest.TestCase):
    def setUp(self):
        self.readers = {k:lambda:["observed"] for k in ("relationships","benchmark","profile")}

    def test_rejected(self):
        for call in [("close",{}),("finish",{"focus":"profile"}),("profile",{"file":"x"}),("benchmark",{})]:
            with self.assertRaises(ValueError):
                plan({},self.readers,lambda *args:call)

    @patch.dict(os.environ,OPENAI_API_KEY="fake")
    @patch("http.client.HTTPSConnection")
    def test_budget(self,client):
        with self.assertRaises(ValueError):
            Chat("openai","mock",1e-10,[1,1])({}, {}, [])
        client.assert_not_called()

    @patch("http.client.HTTPConnection")
    def test_tool_choice(self,client):
        response = client.return_value.getresponse.return_value
        response.status = 200
        def answer(name,args):
            tool = dict(function=dict(name=name,arguments=json.dumps(args)))
            return json.dumps(dict(choices=[dict(message=dict(tool_calls=[tool]))]))
        response.read.side_effect = [answer("profile",{}),answer("relationships",{}),
                                     answer("finish",{"focus":"profile"})]
        facts,focus = plan({},self.readers,Chat("ollama","mock"))
        self.assertEqual(list(facts),["profile","relationships"])
        self.assertEqual(focus,"profile")

    @patch.dict(os.environ,OPENAI_API_KEY=" sk-fake ")
    @patch("http.client.HTTPSConnection")
    def test_private_auth_error(self,client):
        response = client.return_value.getresponse.return_value
        response.status = 401
        for code in ("invalid_api_key","ip_not_authorized","unknown"):
            response.read.return_value = json.dumps({"error":{"code":code,"message":"sk-fake"}})
            with self.assertRaisesRegex(ValueError,"401") as caught:
                Chat("openai","mock",1,[1,1])({}, {}, [])
            self.assertNotIn("sk-fake",str(caught.exception))
            if code!="unknown":
                self.assertIn(code,str(caught.exception))
        self.assertEqual(client.return_value.request.call_args.args[3]["Authorization"],"Bearer sk-fake")

    @patch.dict(os.environ,OPENAI_API_KEY="sk-fakesk-fake")
    def test_double_paste(self):
        with self.assertRaisesRegex(ValueError,"twice"):
            Chat("openai","mock",1,[1,1])
