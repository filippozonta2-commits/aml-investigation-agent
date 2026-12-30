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
