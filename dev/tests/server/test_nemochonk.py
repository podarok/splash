"""Mistral 5's chat format: its prompts, its calls that nothing closes and their grammar."""

import json
import re
import unittest
from dataclasses import replace

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_quoted_tokens import served
from dev.tests.tool_output import Reader, put, streamed_arguments, tool_policy
from server import constraints, tool_schema
from server import protocol as wire
from server.chat_format import NEMOCHONK
from server.dialects import scoring
from server.errors import APIError
from server.output import OutputReader
from server.reasoning_steps import later_opening, step_of

CITY = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
SCHEMAS = {"weather": CITY, "time": {"type": "object"}}
SETTINGS = '[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS]'


def family():
    return next(each for each in served() if each.name == "nemochonk")


def served_app(**options):
    """The family's app under the server's `options`."""
    return fixtures.make_frontend(
        family().tokenizer,
        max_context=8192,
        request_timeout=fixtures.FOREVER,
        chat_format=family().chat_format,
        **options,
    )


def user(text):
    return {"role": "user", "content": text}


def called(*calls, **message):
    """An assistant's message with the calls (id, name, arguments)."""
    return (
        {"role": "assistant", "content": ""}
        | message
        | {
            "tool_calls": [
                {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
                for i, n, a in calls
            ]
        }
    )


def result(call_id, text):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


class PromptTests(unittest.TestCase):
    def prompt(self, messages, app=None, **fields):
        fields = {"reasoning_effort": "low"} | fields
        job = family().job({"messages": messages} | fields, app)
        return family().decode(job.prompt_tokens)

    def test_a_conversation_is_laid_out_as_mistral_common_lays_it_out(self):
        paris, now = ("a", "weather", '{"city": "Paris"}'), ("b", "time", "{}")
        asked, more = "ask[/INST]", "[INST]more[/INST]"
        said = {"role": "assistant", "content": "said"}
        system = {"role": "system", "content": "now"}
        for messages, expected in (
            ([user("ask"), said, user("more")], f"{asked}said</s>{more}"),
            # Reasoning stays in the history, before the text and the calls.
            (
                [user("ask"), said | {"reasoning_content": "why"}, user("more")],
                f"{asked}[THINK]why[/THINK]said</s>{more}",
            ),
            (
                [user("ask"), called(paris, reasoning="why"), result("a", "sun")],
                f"{asked}[THINK]why[/THINK][TOOL_CALLS]weather[ARGS]"
                '{"city": "Paris"}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]',
            ),
            # Results come in their calls' order, and one may lack its call.
            (
                [user("ask"), called(paris, now), result("b", "1"), result("a", "sun")],
                f'{asked}[TOOL_CALLS]weather[ARGS]{{"city": "Paris"}}[TOOL_CALLS]time'
                "[ARGS]{}</s>[TOOL_RESULTS]sun[/TOOL_RESULTS]"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            # A call whose arguments are no object stays the call that the model wrote.
            (
                [user("ask"), called(("a", "time", '{"a": "b"c"}'), now)]
                + [result("a", "error"), result("b", "1")],
                f'{asked}[TOOL_CALLS]time[ARGS]{{"a": "b"c"}}[TOOL_CALLS]time[ARGS]{{}}'
                "</s>[TOOL_RESULTS]error[/TOOL_RESULTS][TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            (
                [user("ask"), said, result("a", "ok"), user("more")],
                f"{asked}said</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]{more}",
            ),
            # Calls of one id take its results in turn, and the last one any more.
            (
                [user("ask"), called(now, ("a", "time", "{}"), now)]
                + [result(*each) for each in ("x0", "b1", "b3", "a2", "b4")],
                f"{asked}{'[TOOL_CALLS]time[ARGS]{}' * 3}</s>"
                + "".join(f"[TOOL_RESULTS]{n}[/TOOL_RESULTS]" for n in "12340"),
            ),
            (
                [user("ask"), called(now), user("more")],
                f"{asked}[TOOL_CALLS]time[ARGS]{{}}</s>{more}",
            ),
            (
                [user("ask"), said, called(now, content="and"), result("b", "1")],
                f"{asked}said\n\nand[TOOL_CALLS]time[ARGS]{{}}</s>"
                "[TOOL_RESULTS]1[/TOOL_RESULTS]",
            ),
            (
                [user("ask"), {"role": "assistant", "content": ""}, user("more")],
                f"{asked}</s>{more}",
            ),
            # A system message past the head is told as the user's.
            ([user("ask"), system, said], "ask\n\nnow[/INST]said</s>"),
            (
                [user("ask"), called(now), result("b", "1"), system, system, said],
                f"{asked}[TOOL_CALLS]time[ARGS]{{}}</s>[TOOL_RESULTS]1[/TOOL_RESULTS]"
                "[INST]now\n\nnow[/INST]said</s>",
            ),
            (
                [user("ask"), said, system, user("more")],
                f"{asked}said</s>[INST]now\n\nmore[/INST]",
            ),
            ([user("ask"), said, system], f"{asked}said</s>[INST]now[/INST]"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    self.prompt(messages), f"<s>{SETTINGS % 'low'}[INST]{expected}"
                )

    def test_tools_and_the_effort_stand_before_the_first_question(self):
        system, tool = {"role": "system", "content": "Be brief."}, {"name": "time"}
        options = {"tools": [{"type": "function", "function": tool}]}
        prompt = (
            "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]"
            '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "time", '
            '"description": "", "parameters": {}}}][/AVAILABLE_TOOLS]'
            f"{SETTINGS}[INST]Hi[/INST]"
        )
        # A custom template that would tell the model any effort, too.
        source = family().chat_format.template
        lenient = source.replace("not in ['low', 'high', 'max']", "is none")
        self.assertNotEqual(lenient, source)
        for app in (family().frontend(), family().frontend(lenient)):
            for effort, level in (
                (None, "high"),
                ("none", "low"),
                ("minimal", "low"),
                ("low", "low"),
                ("medium", "high"),
                ("xhigh", "max"),
                ("max", "max"),
            ):
                told = prompt % level
                sent = {"reasoning_effort": effort}
                for fields in (sent, {"chat_template_kwargs": sent}):
                    with self.subTest(app=app, fields=fields):
                        self.assertEqual(
                            self.prompt([system, user("Hi")], app, **fields, **options),
                            told,
                        )
            self.assertEqual(
                app.reasoning,
                {
                    "thinks": True,
                    "efforts": ["low", "high", "max"],
                    "default": "high",
                    "off": False,
                },
            )
            self.assertEqual(
                app.effort_aliases,
                {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"},
            )
        job = family().job({"messages": [system, user("Hi")]} | options)
        self.assertEqual(job.prompt_tokens[job.head_tokens], family().added["[INST]"])

    def test_an_answer_s_schema_stands_among_the_settings(self):
        schema = {"type": "object", "properties": {"b": {}, "a": {}}}
        told = '[MODEL_SETTINGS]{"json_schema": %s, "reasoning_effort": "low"}'
        wrapper = {"name": "answer", "strict": True, "schema": schema}
        for asked, expected in (
            ({"type": "json_schema", "json_schema": wrapper}, json.dumps(schema)),
            ({"type": "json_object"}, '{"type": "object"}'),
        ):
            with self.subTest(asked=asked):
                self.assertIn(
                    told % expected,
                    self.prompt([user("ask")], response_format=asked),
                )

    def test_messages_of_one_role_render_as_one(self):
        def text(value):
            return {"type": "text", "text": value}

        image = {"type": "image"}
        for contents, expected in (
            (["a", "b"], "a\n\nb"),
            ([[text("a"), text("b")], [text("c")]], "ab\n\nc"),
            # A turn's only image stands before its text, unless text follows it.
            ([[text("a"), image]], "[IMG]a"),
            ([[text("a"), image, text("b")]], "a[IMG]b"),
            (["a", [image, image]], "a[IMG][IMG]"),
        ):
            with self.subTest(contents=contents):
                rendered = family().tokenizer.apply_chat_template(
                    [{"role": "user", "content": content} for content in contents],
                    chat_template=family().chat_format.template,
                    tokenize=False,
                )
                self.assertTrue(rendered.endswith(f"[INST]{expected}[/INST]"), rendered)

    def test_a_score_is_read_past_an_empty_block_of_reasoning(self):
        judged, _ = scoring.prepare_judgment(
            family().app,
            fixtures.judgment_body(),
            deadline=fixtures.FOREVER,
            disconnected=fixtures.stays_connected,
        )
        text = family().decode(judged.prompt_tokens)
        self.assertIn(SETTINGS % "low", text)
        self.assertTrue(text.endswith("[/INST][THINK][/THINK]"), text)

    def test_an_image_is_refused(self):
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}
        with self.assertRaisesRegex(APIError, "image input is not supported"):
            self.prompt([user([part])])


class ReadingTests(unittest.TestCase):
    def read(self, text, size=None, incomplete=False, streaming=False):
        reader = Reader(
            tool_policy(SCHEMAS), "0abc", chat_format=NEMOCHONK, streaming=streaming
        )
        pieces = [text[at : at + size] for at in range(0, len(text), size)]
        reasoning, content, calls, events = reader.read(pieces, incomplete)
        self.assertEqual(
            streamed_arguments(events),
            "".join(call["function"]["arguments"] for call in calls),
        )
        functions = [call["function"] for call in calls]
        return reasoning, content, [(f["name"], f["arguments"]) for f in functions]

    def test_an_answer_and_its_calls_read_as_written_in_any_pieces(self):
        braces = '{"city": "a}] {\\"b\\": 1"}'
        laid_out = '{\n  "city": "\\u0041"\n}'
        for text, expected in (
            ("Hello", ("", "Hello", [])),
            ("[THINK]Look.[/THINK]Hello", ("Look.", "Hello", [])),
            ("[THINK][/THINK]Hello", ("", "Hello", [])),
            (
                f"So.[TOOL_CALLS]weather[ARGS]{braces}[TOOL_CALLS]weather[ARGS]{laid_out}",
                ("", "So.", [("weather", braces), ("weather", laid_out)]),
            ),
            # A call ends the reasoning it opens in.
            ("[THINK]Look.[TOOL_CALLS]time[ARGS]{}", ("Look.", "", [("time", "{}")])),
            ("[TOOL_CALLS]time[ARGS]", ("", "", [("time", "{}")])),
            (
                f"[THINK]So.[/THINK]\n[TOOL_CALLS]weather[ARGS]{braces}"
                "[TOOL_CALLS]time[ARGS]{}",
                ("So.", "", [("weather", braces), ("time", "{}")]),
            ),
            # What follows a call's object is text again.
            (
                "So.[TOOL_CALLS]time[ARGS]{}\n\nDone. [TOOL_CALLS]time[ARGS]{ }}",
                ("", "So.\n\nDone. }", [("time", "{}"), ("time", "{ }")]),
            ),
            (
                f"[THINK]Look.[TOOL_CALLS]weather[ARGS]{braces}\nWait.[/THINK]So.",
                ("Look.\nWait.", "So.", [("weather", braces)]),
            ),
            ("Look: time[ARGS]{}", ("", "Look: time[ARGS]{}", [])),
            ("tide[ARGS]{}", ("", "tide[ARGS]{}", [])),
            ("time", ("", "time", [])),
            # What is no name, or no object after it, is text.
            ("[TOOL_CALLS]time{}", ("", "[TOOL_CALLS]time{}", [])),
            ("[TOOL_CALLS]time[ARGS]now", ("", "[TOOL_CALLS]time[ARGS]now", [])),
        ):
            for size in range(1, len(text) + 1):
                for streaming in (False, True):
                    with self.subTest(text=text, size=size, streaming=streaming):
                        self.assertEqual(
                            self.read(text, size, streaming=streaming), expected
                        )

    def test_a_stream_gives_arguments_that_do_not_parse_as_written(self):
        # The client refuses the call and the model goes on; as text it would end the turn.
        text = '[TOOL_CALLS]time[ARGS]{"a[TOOL_CALLS]time[ARGS]{}'
        whole = ("time", "{}")
        for streaming, expected in (
            (False, ("", '[TOOL_CALLS]time[ARGS]{"a', [whole])),
            (True, ("", "", [("time", '{"a'), whole])),
        ):
            for size in range(1, len(text) + 1):
                with self.subTest(size=size, streaming=streaming):
                    self.assertEqual(
                        self.read(text, size, streaming=streaming), expected
                    )

    def test_a_call_is_sent_whole_once_it_ends(self):
        call = '[TOOL_CALLS]weather[ARGS]{"city": "Paris"}'
        reader = Reader(tool_policy(SCHEMAS), chat_format=NEMOCHONK, streaming=True)
        self.assertEqual(put(reader, call, 1), [])
        self.assertEqual([kind for kind, _ in put(reader, call)], ["tool", "tool"])
        self.assertEqual(self.read(call[:-1], 1, incomplete=True), ("", "", []))

    def test_calls_differ_in_nine_letters_of_their_ids(self):
        reader = Reader(tool_policy(SCHEMAS), "0abcde", chat_format=NEMOCHONK)
        put(reader, "[TOOL_CALLS]time[ARGS]{}" * 11)
        _, calls, _ = reader.finish()
        kept = {re.sub("[^a-zA-Z0-9]", "", call["id"])[:9] for call in calls}
        self.assertEqual(len(kept), 11)


class FaultTests(unittest.TestCase):
    def test_a_refused_call_s_fault_is_told_without_its_text(self):
        def faults(body):
            policy = tool_policy({"bash": {"type": "object", "required": ["command"]}})
            reader = Reader(policy, "0123", chat_format=NEMOCHONK)
            put(reader, "[TOOL_CALLS]bash[ARGS]" + body, None)
            reader.finish(False)
            self.assertEqual(len(reader.rejections), len(reader.faults))
            return reader.faults

        for body, said in (
            ('{"command": "echo "k" z"}', "Expecting ',' delimiter, 19 of 25"),
            ('{"command": "a \\$x"}', "Invalid \\escape, 15 of 20"),
        ):
            with self.subTest(body=body):
                (fault,) = faults(body)
                self.assertTrue(fault.startswith(said), fault)
                for word in ("command", "echo"):
                    self.assertNotIn(word, fault)
        self.assertEqual(faults('{"command": "ls"}'), [])


class GrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, cls.chat_format = family().tokenizer, family().chat_format
        stop = cls.tokenizer.convert_tokens_to_ids("</s>")
        ready = wire.ReadyEvent(4, 4096, False, len(cls.tokenizer), 9, (stop,))
        cls.factory = constraints.ConstraintFactory(
            constraints.ConstraintFactory.table(
                cls.tokenizer, cls.chat_format, ready.vocabulary_size
            ),
            ready,
        )

    def accepts(self, text, choice, parallel=True, strict=True, schema=None):
        tools = [
            {
                "type": "function",
                "function": {"name": name, "parameters": parameters, "strict": strict},
            }
            for name, parameters in SCHEMAS.items()
            if not strict or name == "weather"
        ]
        policy = tool_schema.normalize_tools(tools, choice, parallel)[1]
        grammar = tool_schema.tool_grammar(
            policy, False, schema, chat_format=self.chat_format
        )
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        matcher = self.factory.create(grammar).matcher
        return matcher.consume_tokens(tokens) and matcher.is_accepting()

    def test_calls_end_a_turn_and_take_their_tool_s_arguments(self):
        call = '[TOOL_CALLS]weather[ARGS]{"city": "Zürich"}'
        free = '[TOOL_CALLS]time[ARGS]{"any": [1]}'
        for text, options, accepted in (
            (call, {"choice": "required"}, True),
            (f"[THINK]So.[/THINK]{call}{call}", {"choice": "required"}, True),
            (call + call, {"choice": "required", "parallel": False}, False),
            (f"{call}Done.", {"choice": "required"}, False),
            (f"Look.{call}", {"choice": "required"}, False),
            ('[TOOL_CALLS]weather[ARGS]{"time": 2}', {"choice": "required"}, False),
            (free, {"choice": "required", "strict": False}, True),
            ("Hello", {"choice": "auto"}, True),
            (f"Look.{call}{call}", {"choice": "auto"}, True),
            (f"Look.{call}", {"choice": "auto", "parallel": False}, True),
            (f"{call}Done.", {"choice": "auto"}, False),
            ('{"a":1}', {"choice": "auto", "schema": {"type": "object"}}, True),
            (call, {"choice": "auto", "schema": {"type": "object"}}, True),
        ):
            with self.subTest(text=text, options=options):
                self.assertEqual(self.accepts(text, **options), accepted)

    def test_a_tokenizer_that_lacks_a_tag_of_calls_is_refused(self):
        constraints.validate_tokenizer(self.tokenizer, self.chat_format)
        syntax = replace(self.chat_format.call_syntax, name_close_id=1)
        with self.assertRaisesRegex(constraints.TokenizerContractError, "ARGS"):
            constraints.validate_tokenizer(
                self.tokenizer, replace(self.chat_format, call_syntax=syntax)
            )


class ServingTests(fixtures.HarnessTestCase):
    def test_a_request_at_none_may_reason_and_call(self):
        output = '[THINK]Hm.[/THINK]Look.[TOOL_CALLS]weather[ARGS]{"city": "Paris"}'
        tokens = family().tokenizer.encode(output, add_special_tokens=False)
        harness = self.harness(
            fixtures.FakeRuntime(fixtures.Plan([tokens])),
            tokenizer=family().tokenizer,
            chat_format=family().chat_format,
            max_context=4096,
        )
        tool = {"type": "function", "function": {"name": "weather", "parameters": CITY}}
        body = fixtures.chat_body(tools=[tool], reasoning_effort="none")
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        message = json.loads(payload)["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "Hm.")
        self.assertEqual(message["content"], "Look.")
        self.assertEqual(len(message["tool_calls"]), 1)

    def test_a_budget_of_0_leaves_the_block_it_always_opens(self):
        # Kept from opening one, it wrote its reasoning as the answer.
        tokens = family().tokenizer.encode(
            "[THINK]H[/THINK]4", add_special_tokens=False
        )
        runtime = fixtures.FakeRuntime(*[fixtures.Plan([tokens])] * 2)
        harness = self.harness(
            runtime,
            tokenizer=family().tokenizer,
            chat_format=family().chat_format,
            max_context=4096,
        )
        for sent, limit in ((0, 1), (5, 5)):
            body = fixtures.chat_body(max_tokens=64, thinking_token_budget=sent)
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 200, payload)
            self.assertEqual(runtime.requests[-1].frame.thinking_budget.tokens, limit)

    def test_a_budget_behind_an_opening_waits_for_no_start(self):
        # The engine takes a budget with a start as spent where the prompt does not end with it.
        tokens = family().tokenizer.encode("H[/THINK]4", add_special_tokens=False)
        for opening, start in ((None, family().chat_format.think_start_ids), ("So, ", ())):
            with self.subTest(opening=opening):
                runtime = fixtures.FakeRuntime(fixtures.Plan([tokens]))
                harness = self.harness(
                    runtime,
                    tokenizer=family().tokenizer,
                    chat_format=family().chat_format,
                    max_context=4096,
                    reasoning_opening=opening,
                )
                body = fixtures.chat_body(max_tokens=64, thinking_token_budget=5)
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", body
                )
                self.assertEqual(status, 200, payload)
                budget = runtime.requests[-1].frame.thinking_budget
                self.assertEqual((budget.tokens, tuple(budget.start)), (5, tuple(start)))

    def test_a_step_that_continues_thinks_within_a_cap_behind_the_same_prompt(self):
        app = served_app(reasoning_by_step=64)
        said = called(("a", "weather", "{}"), reasoning_content="why")

        def job(answer=None, **fields):
            messages = [user("ask")]
            if answer is not None:
                messages += [said, result("a", answer)]
            body = {"model": "test-model", "messages": messages}
            return app.prepare(body | fields, deadline=fixtures.FOREVER)

        person, continued, failed = job(), job("ok"), job("Error: x")
        self.assertIsNone(person.thinking_token_budget)
        self.assertIsNone(failed.thinking_token_budget)
        self.assertEqual(continued.thinking_token_budget, 64)
        asked = list(person.prompt_tokens)
        self.assertEqual(list(continued.prompt_tokens)[: len(asked)], asked)
        # The smaller of the cap and the request's own.
        for own, used in ((16, 16), (4096, 64), (-1, 64)):
            with self.subTest(own=own):
                capped = job("ok", thinking_token_budget=own)
                self.assertEqual(capped.thinking_token_budget, used)
        self.assertEqual(job(thinking_token_budget=4096).thinking_token_budget, 4096)
        self.assertEqual(
            app.reasoning_steps.stats(), {"asked": 2, "failed": 1, "continued": 4}
        )

    def test_a_step_behind_a_failed_call_has_a_cap_of_its_own(self):
        app = served_app(reasoning_by_step=64, reasoning_after_failure=256)
        said = called(("a", "weather", "{}"), reasoning_content="why")

        def budget(*answer, **fields):
            messages = [user("ask"), *((said, *answer) if answer else ())]
            body = {"model": "test-model", "messages": messages}
            job = app.prepare(body | fields, deadline=fixtures.FOREVER)
            return job.thinking_token_budget

        failed = result("a", "Error: x")
        self.assertEqual(budget(failed), 256)
        self.assertEqual(budget(failed, thinking_token_budget=16), 16)
        self.assertEqual(budget(failed, thinking_token_budget=4096), 256)
        self.assertEqual(budget(result("a", "ok")), 64)
        self.assertIsNone(budget())
        with self.assertRaises(ValueError):
            served_app(reasoning_after_failure=256)

    def test_a_reasoning_instruction_ends_the_first_system_message(self):
        told, plain = served_app(reasoning_instruction="Reason so."), served_app()

        def ids(app, *messages):
            body = {"model": "test-model", "messages": list(messages)}
            return list(app.prepare(body, deadline=fixtures.FOREVER).prompt_tokens)

        def system(content):
            return {"role": "system", "content": content}

        ask, both = user("ask"), system("Rules.\n\nReason so.")
        for messages, same in (
            ([ask], [system("Reason so."), ask]),
            ([system("Rules."), ask], [both, ask]),
            ([system([{"type": "text", "text": "Rules."}]), ask], [both, ask]),
        ):
            with self.subTest(messages=messages):
                self.assertEqual(ids(told, *messages), ids(plain, *same))


class OpeningTests(unittest.TestCase):
    def test_the_prompt_opens_the_reasoning_unless_there_is_to_be_none(self):
        opened, plain = served_app(reasoning_opening="So, "), served_app()

        def job(app, effort):
            body = {"model": "test-model", "messages": [user("ask")]}
            return app.prepare(
                body | {"reasoning_effort": effort}, deadline=fixtures.FOREVER
            )

        high, was = job(opened, "high"), job(plain, "high")
        start = family().chat_format.think_start_ids
        added = list(high.prompt_tokens)[len(was.prompt_tokens) :]
        self.assertEqual(
            list(high.prompt_tokens)[: len(was.prompt_tokens)], list(was.prompt_tokens)
        )
        self.assertEqual(tuple(added[: len(start)]), tuple(start))
        self.assertEqual(family().tokenizer.decode(added[len(start) :]), "So, ")
        self.assertEqual((high.thinking, high.opening), (True, "So, "))
        none = job(opened, "none")
        self.assertEqual(none.prompt_tokens, job(plain, "none").prompt_tokens)
        self.assertEqual((none.thinking, none.opening), (False, ""))

    def test_a_history_with_the_opening_takes_the_later_one(self):
        said = {"role": "assistant", "reasoning_content": "So, yes.", "content": "Done."}
        chat = [user("ask"), said, user("more")]

        def opening(later, messages):
            app = served_app(reasoning_opening="So, ", later_reasoning_opening=later)
            body = {"model": "test-model", "messages": messages}
            job = app.prepare(body, deadline=fixtures.FOREVER)
            self.assertEqual(job.thinking, bool(job.opening))
            return job.opening

        for later, messages, expected in (
            ("Step {step}: ", chat[:1], "So, "),
            ("Step {step}: ", chat, "Step 2: "),
            ("First, \nNow, ", chat, "First, "),
            ("First, \nNow, ", [*chat, said, user("on")], "Now, "),
            ("First, \nNow, ", [*chat, said, user("on"), said, user("on")], "First, "),
            ("none", chat, ""),
            (None, chat, "So, "),
        ):
            with self.subTest(later=later, expected=expected):
                self.assertEqual(opening(later, messages), expected)

    def test_a_later_opening_names_the_tools_that_answered(self):
        later = "{tool} says that\n{failed} failed, as\nNow, \nThen, "
        app = served_app(reasoning_opening="So, ", later_reasoning_opening=later)
        one, two = ("a", "weather", "{}"), ("b", "time", "{}")

        def opening(*messages):
            body = {"model": "test-model", "messages": [user("ask"), *messages]}
            return app.prepare(body, deadline=fixtures.FOREVER).opening

        both = called(one, two)
        for messages, expected in (
            ((called(one), result("a", "sun")), "weather says that"),
            ((both, result("a", "sun"), result("b", "5")), "weather, time says that"),
            ((both, result("a", "sun"), result("b", "Error: x")), "time failed, as"),
            ((called(one), result("a", "sun"), user("more")), "Now, "),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(opening(*messages), expected)

    def test_a_step_s_prompt_begins_with_the_last_one_and_its_opening(self):
        # The cache serves a prompt only as far as it repeats the last one, so the history keeps the openings.
        later = "{tool} says that\n{failed} failed, as\nNow, "
        app = served_app(reasoning_opening="So,", later_reasoning_opening=later)
        messages, last = [user("ask")], []
        for number, answer in enumerate(("sun", "Error: x", "rain", "snow")):
            body = {"model": "test-model", "messages": messages}
            job = app.prepare(body, deadline=fixtures.FOREVER)
            tokens = list(job.prompt_tokens)
            self.assertEqual(tokens[: len(last)], last)
            last = tokens
            call = called(
                (f"c{number}", "weather", "{}"), reasoning_content=job.opening + " yes."
            )
            messages = [*messages, call, result(f"c{number}", answer)]

    def test_the_opening_never_reaches_the_answer(self):
        opening = "So, first [THINK] of all: "
        outputs = {
            "yes.[/THINK]Done.": ("yes.", "Done."),
            "[/THINK]Done.": ("", "Done."),
            "yes.\n[/THINK]\n\nDone.": ("yes.", "Done."),
            "cut": ("cut", ""),
            "": ("", ""),
            # What the model itself writes there again is its own answer, and stays.
            "yes.[/THINK]So, done.": ("yes.", "So, done."),
        }
        for output, (thought, answer) in outputs.items():
            for size in (1, 3, 7, 100):
                with self.subTest(output=output, size=size):
                    reader = OutputReader(
                        family().chat_format, None, "id", thinking=True, opening=opening
                    )
                    events = []
                    for start in range(0, len(output), size):
                        events += reader.put(output[start : start + size])
                    events += reader.finish()
                    said = {"reasoning_content": "", "content": ""}
                    for kind, text in events:
                        said[kind] += text
                    self.assertEqual(said["content"].strip(), answer)
                    self.assertEqual(
                        said["reasoning_content"].strip(), (opening + thought).strip()
                    )

    def test_the_client_reads_the_opening_as_reasoning(self):
        reader = OutputReader(
            family().chat_format, None, "id", thinking=True, opening="So, "
        )
        events = [*reader.put("yes.[/THINK]Done."), *reader.finish()]
        said = {
            kind: "".join(text for each, text in events if each == kind)
            for kind in ("reasoning_content", "content")
        }
        self.assertEqual(said, {"reasoning_content": "So, yes.", "content": "Done."})


class StepTests(unittest.TestCase):
    def test_a_step_is_a_person_s_a_failure_s_or_a_continuation(self):
        ask, said = user("ask"), {"role": "assistant", "content": ""}

        def results(*contents):
            return [ask, said, *(result("a", text) for text in contents)]

        for expected, messages in (
            ("asked", [ask]),
            ("asked", [ask, said]),
            # A person's message beside results is still a person's.
            ("asked", [*results("Error: x"), ask]),
            ("continued", results("ok", "")),
            ("continued", results(None)),
            ("continued", results("12 matches for error in log.txt")),
            ("continued", results('{"output": "x", "exit_code": 0, "error": null}')),
            ("continued", results('{"error')),
            ("continued", results('[{"error": "x"}]')),
            ("continued", results("x\nExit code: 0")),
            ("continued", results("x\nExit code: 1\ny")),
            ("continued", results("the exit code: 1")),
            ("failed", results("ok", "Error: x")),
            ("failed", results("  Traceback (most recent call last):\n x")),
            ("failed", results([{"type": "text", "text": "Exit code 1\nx"}])),
            ("failed", results("x\nExit code: 127\n")),
            ("failed", results('{"output": "x", "exit_code": 1, "error": null}')),
            ("failed", results('{"error": "no such file"}')),
            ("failed", results('{"success": false}')),
            ("failed", results('{"status": "error"}')),
        ):
            with self.subTest(messages=messages):
                self.assertEqual(step_of(messages), expected)

    def test_a_notice_of_the_client_is_no_person_s_message(self):
        ask, said = user("ask"), {"role": "assistant", "content": ""}
        limit = (
            "Your last response hit the output token limit (stop reason: length). "
            "Do not apologize, recap, or repeat yourself."
        )
        restarted = "The server restarted while you were working."

        def ran(state, text, kind="shell"):
            return (
                f'<background-result kind="{kind}" id="sh_1" state="{state}" '
                f'command="a > b\nc">\n{text}\n</background-result>'
            )

        ok, error = result("a", "ok"), result("a", "Error: x")
        note = {"role": "system", "content": "The tools have changed."}
        for expected, ends in (
            ("continued", [user(limit)]),
            ("continued", [user([{"type": "text", "text": limit}])]),
            ("continued", [user(restarted + " Continue from where you left off."), note]),
            ("continued", [user(ran("completed", "x\n\nExit code: 0"))]),
            ("continued", [ok, note]),
            ("continued", [ok, user(ran("completed", "x")), user(limit)]),
            ("failed", [user(ran("completed", "x\n\nExit code: 1"))]),
            ("failed", [user(ran("completed", "Error: no such file"))]),
            ("failed", [user('<shell id="a" state="completed">\nError: x\n</shell>')]),
            # What the tag looks like further on, in the command or in its output, does not end it.
            ("failed", [user('<shell id="a" state="completed">\nError: x\n<a href="y">z</a>\n</shell>')]),
            ("failed", [user('<shell id="a" state="completed" command="echo "a">b">\nError: x\n</shell>')]),
            ("continued", [user('<shell id="a" state="completed" command="grep "x" y">\nz\n</shell>')]),
            ("failed", [user(ran("error", "Model unavailable", "subagent"))]),
            ("failed", [error, user(limit)]),
            # A person who writes beside a notice, or quotes one, is still asked for.
            ("asked", [note]),
            ("asked", [user(limit), ask]),
            ("asked", [ask, user(limit)]),
            ("asked", [user([{"type": "text", "text": limit}, {"type": "image"}])]),
            ("asked", [user(limit + "\nWhy?")]),
            ("asked", [user("Why? " + limit)]),
            ("asked", [user(restarted + " Did the edit save?")]),
            ("asked", [user("Your last response hit the output token limit, so be brief")]),
            ("asked", [user(ran("completed", "x") + "\nWhy?")]),
        ):
            with self.subTest(ends=ends):
                self.assertEqual(step_of([ask, said, *ends]), expected)

    def test_a_failed_notice_does_not_name_the_tool_that_ended_well(self):
        failed = user('<subagent sessionID="s" state="error">\nx\n</subagent>')
        messages = [user("ask"), called(("a", "weather", "{}")), result("a", "ok")]
        lines = ["{failed} failed", "{tool} ended", "so"]
        self.assertEqual(later_opening(messages, lines), "weather ended")
        self.assertEqual(later_opening([*messages, failed], lines), "so")
        # A call without an id is not the notice's either.
        del messages[1]["tool_calls"][0]["id"], messages[2]["tool_call_id"]
        self.assertEqual(later_opening(messages, lines), "weather ended")
        self.assertEqual(later_opening([*messages, failed], lines), "so")


if __name__ == "__main__":
    unittest.main()
