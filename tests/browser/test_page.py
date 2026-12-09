"""The web page, as a reader uses it."""

import re

import pytest
from playwright.sync_api import Page, expect

from tests.browser.conftest import EXAMPLES, Locked, Problems

pytestmark = pytest.mark.browser

REGION = EXAMPLES[0]
DONE = re.compile(r"^(Answered in|No answer)")


def ask(page: Page, question: str) -> None:
    page.fill("#question", question)
    page.press("#question", "Enter")
    expect(page.locator("#phase")).to_have_text(DONE, timeout=15_000)


def answer_text(page: Page) -> str:
    return " ".join(page.locator("#answer .s").all_inner_texts())


def test_a_streamed_answer_cites_the_passages_beside_it(page: Page, open_server: str) -> None:
    page.goto(open_server)
    expect(page.locator("#status")).to_have_class(re.compile(r"\bready\b"))
    expect(page.locator("#status-text")).to_contain_text("passages indexed")
    with page.expect_response("**/v1/query/stream") as streamed:
        page.get_by_role("button", name=REGION).click()
    assert streamed.value.headers["content-type"].startswith("text/event-stream")
    expect(page.locator("#phase")).to_have_text(re.compile(r"^Answered in"), timeout=15_000)

    assert page.locator("#answer .s").count() >= 1
    cites = page.locator("#answer .cite")
    assert cites.count() >= 1
    assert page.locator("#answer .cite.unknown").count() == 0  # every citation is listed
    for rank in cites.all_inner_texts():
        expect(page.locator(f"#src-{rank}")).to_be_visible()
    expect(page.locator("#checks")).to_be_visible()
    # A link to the question, kept in the fragment so it never reaches a server log.
    assert "#q=" in page.url


def test_pointing_at_a_sentence_lights_its_passage_and_the_thread(
    page: Page, open_server: str
) -> None:
    page.goto(open_server)
    ask(page, REGION)
    sentence = page.locator("#answer .s").first
    sentence.hover()
    expect(sentence).to_have_class(re.compile(r"\blit\b"))
    lit = page.locator(".src.lit")
    expect(lit.first).to_be_visible()
    assert page.locator("#threads path").count() >= 1  # the line from sentence to passage

    page.mouse.move(5, 5)
    expect(page.locator(".src.lit")).to_have_count(0)

    lit_rank = page.locator("#answer .cite").first.inner_text()
    page.locator(f"#src-{lit_rank}").hover()
    expect(page.locator("#answer .s.lit").first).to_be_visible()  # and back again


def test_the_plain_answer_matches_the_streamed_one(page: Page, open_server: str) -> None:
    page.goto(open_server)
    ask(page, REGION)
    streamed = answer_text(page)
    page.goto(open_server)
    page.uncheck("#opt-stream")
    with page.expect_response("**/v1/query") as plain:
        page.fill("#question", REGION)
        page.press("#question", "Enter")
    assert plain.value.headers["content-type"].startswith("application/json")
    expect(page.locator("#phase")).to_have_text(re.compile(r"^Answered in"), timeout=15_000)
    assert answer_text(page) == streamed and streamed


def test_a_question_the_documents_dont_cover_gets_no_answer(page: Page, open_server: str) -> None:
    page.goto(open_server)
    ask(page, "What is the boiling point of mercury in kelvin?")
    expect(page.locator("#phase")).to_have_text(re.compile(r"^No answer"))
    abstention = page.locator("#abstention")
    expect(abstention).to_be_visible()
    expect(abstention.locator("h3")).to_have_text(
        re.compile(r"cover|match|don't answer|couldn't be tied")
    )
    expect(page.locator("#answer")).to_be_empty()


def test_a_follow_up_is_asked_with_the_conversation(page: Page, open_server: str) -> None:
    page.goto(open_server)
    ask(page, REGION)
    expect(page.locator("#question")).to_have_value("")  # ready for the next question
    expect(page.locator("#new-conversation")).to_be_visible()

    with page.expect_request("**/v1/query/stream") as sent:
        page.fill("#question", "and who can request it?")
        page.press("#question", "Enter")
    body = sent.value.post_data_json
    assert isinstance(body, dict)
    history = body["history"]
    assert [turn["question"] for turn in history] == [REGION] and history[0]["answer"]
    expect(page.locator("#phase")).to_have_text(DONE, timeout=15_000)

    expect(page.locator("#earlier .turn")).to_have_count(1)
    expect(page.locator("#earlier .turn-q")).to_have_text(REGION)
    expect(page.locator("#searched-as")).to_contain_text("Searched as")

    page.click("#new-conversation")
    expect(page.locator("#earlier")).to_be_hidden()
    expect(page.locator("#result")).to_be_hidden()
    expect(page.locator("#examples")).to_be_visible()
    with page.expect_request("**/v1/query/stream") as fresh:
        page.fill("#question", REGION)
        page.press("#question", "Enter")
    first = fresh.value.post_data_json
    assert isinstance(first, dict) and "history" not in first


def test_night_mode_is_remembered(page: Page, open_server: str) -> None:
    page.emulate_media(color_scheme="light")
    page.goto(open_server)
    html = page.locator("html")
    paper = "getComputedStyle(document.body).backgroundColor"
    light = page.evaluate(paper)
    page.get_by_role("button", name="Switch to night mode").click()
    expect(html).to_have_attribute("data-theme", "dark")
    dark = page.evaluate(paper)
    assert dark != light
    page.reload()
    expect(html).to_have_attribute("data-theme", "dark")  # set before the page paints
    assert page.evaluate(paper) == dark
    page.get_by_role("button", name="Switch to light mode").click()
    expect(html).to_have_attribute("data-theme", "light")


def test_the_page_fits_a_phone(page: Page, open_server: str) -> None:
    page.set_viewport_size({"width": 375, "height": 812})
    page.goto(open_server)
    ask(page, REGION)
    assert page.evaluate("document.documentElement.scrollWidth") <= 375  # no sideways scroll
    expect(page.locator("#threads")).to_be_hidden()  # passages stack below the answer
    answer = page.locator(".answer-col").bounding_box()
    sources = page.locator(".sources-col").bounding_box()
    assert answer and sources and sources["y"] >= answer["y"] + answer["height"]
    expect(page.locator("#ask-button")).to_be_visible()


def test_a_server_that_needs_a_key_asks_for_one(
    page: Page, locked_server: Locked, problems: Problems
) -> None:
    problems.expected.append(r"status of 401")  # the wrong key, on purpose
    page.goto(locked_server.url)
    expect(page.locator("#key-button")).to_have_text("Add API key")
    page.get_by_role("button", name=REGION).click()
    dialog = page.locator("#key-dialog")
    expect(dialog).to_be_visible()

    page.fill("#key-input", "hrag_00000000_not-a-real-key")
    page.click("#key-save")
    expect(page.locator("#key-why")).to_contain_text("didn't accept", timeout=15_000)
    expect(page.locator("#key-why")).to_have_class(re.compile(r"\bwarn\b"))

    page.fill("#key-input", locked_server.key)
    page.click("#key-save")
    expect(dialog).to_be_hidden()
    expect(page.locator("#phase")).to_have_text(re.compile(r"^Answered in"), timeout=15_000)
    assert locked_server.key not in page.url
    # Kept for this tab only, unless "Remember on this device" was ticked.
    assert page.evaluate("localStorage.getItem('hrag-api-key')") is None
    assert page.evaluate("sessionStorage.getItem('hrag-api-key')") == locked_server.key
