# -*- coding: utf-8 -*-
"""Rebuild the TSI defence-topic deck from the supervisor's original file."""
import copy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement

SRC = "/Users/denol/Documents/TSI-thesis/deck-build/original_from_supervisor.pptx"
DST = "/Users/denol/Downloads/Samcuks_Defence_topic_v2.pptx"

prs = Presentation(SRC)
S = prs.slides


def shp(slide, name):
    for s in slide.shapes:
        if s.name == name:
            return s
    raise KeyError(f"{name} not on slide")


def fill(tf, items, size, lead_bold=True, space_after=None):
    """Rebuild paragraphs, cloning the original paragraph properties (bullets,
    auto-numbering, spacing) so the TSI template styling survives."""
    proto = tf.paragraphs[0]._p.find(qn('a:pPr'))
    proto = copy.deepcopy(proto) if proto is not None else None
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for r in list(tf.paragraphs[0].runs):
        r._r.getparent().remove(r._r)
    first = True
    for item in items:
        if first:
            para, first = tf.paragraphs[0], False
        else:
            para = tf.add_paragraph()
            if proto is not None:
                para._p.insert(0, copy.deepcopy(proto))
        if space_after is not None:
            para.space_after = Pt(space_after)
        lead, rest = item if isinstance(item, tuple) else ("", item)
        for text, bold in ((lead, lead_bold), (rest, False)):
            if text:
                r = para.add_run()
                r.text = text
                r.font.size = Pt(size)
                r.font.bold = bold


def no_bullets(tf):
    for para in tf.paragraphs:
        pPr = para._p.get_or_add_pPr()
        for tag in ('a:buChar', 'a:buAutoNum', 'a:buNone'):
            for e in pPr.findall(qn(tag)):
                pPr.remove(e)
        pPr.append(OxmlElement('a:buNone'))
        pPr.set('marL', '342900')
        pPr.set('indent', '-342900')


# ------------------------------------------------------------------ slide 2
s2 = S[1]
shp(s2, "Title 1").text_frame.paragraphs[0].runs[0].text = "Actuality, Motivation and Problem"
body = shp(s2, "Content Placeholder 2")
body.left, body.top = Inches(0.32), Inches(1.02)
body.width, body.height = Inches(10.3), Inches(5.35)
fill(body.text_frame, [
    ("Context — ",
     "quadruped robots have left the lab. Unitree Go2 brought a research-capable legged platform "
     "to about $1 600 [7], against a $74 500 entry price for Boston Dynamics Spot, and legged "
     "robots are already deployed for inspection, security patrol and search-and-rescue."),
    ("Current practice — ",
     "missions are hand-scripted, and the robot keeps no usable memory of what it has seen. "
     "Navigation and motion are re-coded for every new task, and every mission starts from zero — "
     "the robot cannot answer “where did I see that?”"),
    ("Prior work — ",
     "LLM/VLM agents already ground natural language in robot actions [1], [2], synthesise "
     "quadruped gaits from text [3] and build open-vocabulary object maps [4] — but each system is "
     "a bespoke, one-off integration between one model and one robot stack [5]."),
    ("Missing piece — ",
     "the Model Context Protocol has become the standard way to expose tools to LLM agents [6], "
     "yet it is almost unexplored for embodied control. Cloud-only reasoning also adds latency, "
     "per-mission cost and data-privacy exposure, so a local model must be a first-class option."),
    ("Problem — ",
     "there is no reusable, safe and model-agnostic architecture that lets an LLM/VLM agent execute "
     "natural-language missions on a legged robot and reuse what the robot has already seen."),
], size=15)

# ------------------------------------------------------------------ slide 3
s3 = S[2]
pic = shp(s3, "Picture 6")                     # borrowed RAG diagram — not our architecture
pic._element.getparent().remove(pic._element)

body = shp(s3, "Content Placeholder 2")
body.width = Inches(11.5)
fill(body.text_frame, [
    ("Goal: ",
     "to design, implement and evaluate a model-agnostic agentic control framework that executes "
     "natural-language missions on a quadruped robot, exposing the robot's perception, locomotion "
     "and semantic memory as Model Context Protocol tools and using Vision-Language Models for "
     "scene understanding."),
    ("Object of research: ",
     "autonomous mission execution by quadruped robots under the control of large language and "
     "vision-language models."),
    ("Subject of research: ",
     "the architecture, tool interface and decision loop of an LLM-driven agent in which quadruped "
     "robot skills are exposed as MCP tools covering global navigation, local motion and pose "
     "generation, and a persistent semantic memory of observed objects."),
], size=17)
for r in body.text_frame.paragraphs[0].runs:
    r.font.size = Pt(19)

CARDS = [
    ("Natural language", "Missions are plain sentences, not waypoints"),
    ("MCP tool layer", "Robot skills as standard, reusable agent tools"),
    ("Semantic memory", "The robot recalls what it has seen, and where"),
    ("Model-agnostic", "Same tools driven by a local or a cloud LLM"),
]
c0, c1 = shp(s3, "Card0"), shp(s3, "Card1")
for _ in range(2):                              # two more copies of the styled card
    c1._element.addnext(copy.deepcopy(c1._element))
cards = [c0, c1, s3.shapes[-2], s3.shapes[-1]]
for i, (card, (head, sub)) in enumerate(zip(cards, CARDS)):
    card.name = f"Card{i}"
    card.left, card.width = Inches(0.42 + i * 3.0), Inches(2.85)
    card.text_frame.paragraphs[0].runs[0].text = head
    card.text_frame.paragraphs[1].runs[0].text = sub

# ------------------------------------------------------------------ slide 4
# Text and terms copied verbatim from the officially submitted TSI form.
s4 = S[3]
body = shp(s4, "Content Placeholder 2")
fill(body.text_frame, [
    ("", "Review the state of the art: large language and vision-language models as embodied "
         "agents, tool-calling and the Model Context Protocol (MCP) as an interface between agents "
         "and robotic systems, visual grounding and scene understanding for mobile robots, and "
         "autonomous mission planning for legged platforms "),
    ("", "Design the system architecture: an MCP server exposing the quadruped robot's locomotion, "
         "navigation, and perception capabilities as structured tools, together with a safety and "
         "validation layer constraining agent-issued commands "),
    ("", "Implement the agentic mission-execution pipeline: decomposition of natural-language "
         "missions into executable robot skills, VLM-based scene understanding and object grounding "
         "from onboard cameras, and closed-loop execution with feedback and re-planning "),
    ("", "Evaluate the system on a physical quadruped robot in indoor missions (navigation, "
         "inspection, object search), measuring task success rate, mission completion time, number "
         "of human interventions, and end-to-end latency "),
    ("", "Analyse the results (comparison against scripted and non-agentic baselines, failure-mode "
         "analysis), draw conclusions, and write up the thesis "),
], size=15)
for para, term in zip(body.text_frame.paragraphs,
                      ["30.09.2026", "15.10.2026", "15.11.2026", "15.12.2026", "15.01.2027"]):
    r = para.add_run()
    r.text = "\u2014 " + term
    r.font.size = Pt(15)
    r.font.bold = True

# ------------------------------------------------------------------ slide 5
s5 = S[4]
body = shp(s5, "Content Placeholder 2")
body.height = Inches(4.05)
note = shp(s5, "Note")                          # tuck the caption down to free vertical room
note.top, note.height = Inches(5.55), Inches(0.95)
fill(body.text_frame, [
    ("Platform: ", "Unitree Go2 EDU — unitree_sdk2 (Python, DDS) + ROS 2; camera and 4D LiDAR"),
    ("Agent layer: ", "Model Context Protocol — typed tool schemas, stdio and HTTP transport"),
    ("Reasoning: ", "local LLM (Llama / Qwen via Ollama, vLLM) vs cloud LLM API — one tool set"),
    ("Perception: ", "VLM for scene description, object grounding and anomaly detection"),
    ("Semantic memory: ", "object observations (text, embedding, pose, time) in a vector store, "
                          "queried in natural language"),
    ("Motion stack: ", "global — goal pose, map, path planning; local — gait, body pose, joint motion"),
    ("Safety layer: ", "clamping, time-bounded commands, geofence, watchdog, tool-call audit log"),
    ("Methods: ", "design-science research, prototyping, scenario-based experiments, quantitative "
                  "comparison"),
], size=12)
shp(s5, "Box505").text_frame.paragraphs[0].runs[0].text = (
    "MCP server + safety layer\nnavigate · move · look · remember · recall")
shp(s5, "Box511").text_frame.paragraphs[0].runs[0].text = (
    "Quadruped + VLM → observations → semantic memory")

# ------------------------------------------------------------------ slide 6
s6 = S[5]
body = shp(s6, "Content Placeholder 2")
fill(body.text_frame, [
    ("Working prototype — ",
     "an MCP server exposing quadruped skills (global navigation; local motion and pose; semantic "
     "memory) plus an agent loop that executes natural-language missions, demonstrated in "
     "simulation and on the physical robot."),
    ("Reusable MCP tool schema ",
     "for legged-robot skills that any MCP-capable agent can drive unchanged."),
    ("Persistent semantic map — ",
     "objects observed by the VLM, indexed by pose and queryable in plain language "
     "(“where did you last see my keys?”)."),
    ("Safety layer ",
     "between agent and robot, with a measured count of blocked or malformed tool calls."),
    ("Experimental comparison of local vs cloud reasoning ",
     "over at least 5 mission scenarios × 10 runs: success rate, object-recall accuracy, "
     "end-to-end latency, cost per mission, human interventions and failure modes."),
    ("Documented architecture, limitations and deployment recommendations, ",
     "and the full bachelor thesis text with methodology, experiments and conclusions."),
], size=16)

# ------------------------------------------------------------------ references (new slide)
ref = prs.slides.add_slide(S[1].slide_layout)
ref.shapes.title.text_frame.paragraphs[0].text = "References"
run = ref.shapes.title.text_frame.paragraphs[0].runs[0]
run.font.size, run.font.bold = Pt(28), True
rb = next(p for p in ref.placeholders if p.placeholder_format.idx == 1)
rb.left, rb.top = Inches(0.32), Inches(1.3)
rb.width, rb.height = Inches(11.5), Inches(5.2)
fill(rb.text_frame, [
    ("[1] ", "Ahn, M., Brohan, A., Brown, N. et al. (2022). Do As I Can, Not As I Say: Grounding "
             "Language in Robotic Affordances. Proc. Conference on Robot Learning (CoRL 2022), "
             "PMLR 205. arXiv:2204.01691."),
    ("[2] ", "Liang, J., Huang, W., Xia, F. et al. (2023). Code as Policies: Language Model Programs "
             "for Embodied Control. Proc. IEEE ICRA 2023, pp. 9493\u20139500. arXiv:2209.07753."),
    ("[3] ", "Tang, Y., Yu, W., Tan, J. et al. (2023). SayTap: Language to Quadrupedal Locomotion. "
             "Proc. Conference on Robot Learning (CoRL 2023), PMLR 229. arXiv:2306.07580."),
    ("[4] ", "Gu, Q., Kuwajerwala, A., Morin, S. et al. (2024). ConceptGraphs: Open-Vocabulary 3D "
             "Scene Graphs for Perception and Planning. Proc. IEEE ICRA 2024, pp. 5021\u20135028. "
             "DOI: 10.1109/ICRA57147.2024.10610243."),
    ("[5] ", "Firoozi, R., Tucker, J., Tian, S. et al. (2023). Foundation Models in Robotics: "
             "Applications, Challenges, and the Future. arXiv:2312.07843."),
    ("[6] ", "Anthropic (2024). Introducing the Model Context Protocol, 25 November 2024. "
             "https://modelcontextprotocol.io (accessed 15.09.2026)."),
    ("[7] ", "Unitree Robotics. Go2 Product Specification and unitree_sdk2 Developer Documentation. "
             "https://support.unitree.com (accessed 15.09.2026)."),
], size=14)
no_bullets(rb.text_frame)
ref.shapes._spTree.append(copy.deepcopy(shp(S[1], "Slide Number Placeholder 3")._element))

ids = prs.slides._sldIdLst                      # place References before the closing slide
new = list(ids)[-1]
ids.remove(new)
ids.insert(6, new)

# ------------------------------------------------------------------ consistent title boxes
for sl in prs.slides:
    if sl.slide_layout.name != "Title and Content":
        continue                                # leave the cover and closing slides alone
    for s in sl.shapes:
        if s.name == "Title 1":
            s.left, s.top = Inches(0.32), Inches(0.11)
            s.width, s.height = Inches(11.5), Inches(0.85)

# ------------------------------------------------------------------ SVG icons -> PNG
# Keynote/Preview drop SVG pictures when exporting to PDF, so bake them to raster.
RASTER = "/Users/denol/Documents/TSI-thesis/deck-build/icons/{}.png"
for sl in prs.slides:
    for pic in [s for s in sl.shapes if s.shape_type == 13]:
        # these icons carry no raster fallback: the rId lives on <asvg:svgBlip>
        rid = None
        for el in pic._element.iter():
            rid = el.get(qn('r:embed')) or rid
        if rid is None:
            continue
        target = sl.part.rels[rid].target_part.partname
        if not str(target).lower().endswith('.svg'):
            continue
        png = RASTER.format(str(target).rsplit('/', 1)[-1])
        left, top, w, h = pic.left, pic.top, pic.width, pic.height
        pic._element.getparent().remove(pic._element)
        sl.shapes.add_picture(png, left, top, w, h)

prs.save(DST)
print("saved:", DST)
