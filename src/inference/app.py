"""Local web UI for the three inference pipelines.

python -m src.inference.app    then open http://127.0.0.1:7860
"""
import gradio as gr

from src.inference.caption import caption
from src.inference.classify import classify
from src.inference.colorize import colorize

# The selected model of each task.
CLASSIFICATION_RUN = "6e6ca9d5dfd24a8399a690aa31c0dbdf"
COLORIZATION_RUN = "6c24ee822de240968acd7218559f0190"
CAPTIONING_RUN = "ddcf3e1f0c19415e8598e369edf73932"

TASKS = ("Classification", "Colorization", "Captioning")


def run_task(image_path, task):
    """Return updates for the three result boxes; only the chosen task's is shown."""
    if not image_path:
        raise gr.Error("Add a photo first.")
    species = colored = sentence = None
    try:
        if task == "Classification":
            species = classify(CLASSIFICATION_RUN, image_path, top_k=1)[0][0]  # name only
        elif task == "Colorization":
            colored = colorize(COLORIZATION_RUN, image_path)
        else:
            sentence = caption(CAPTIONING_RUN, image_path)
    except Exception as error:  # show the reason in the page instead of a bare "Error"
        raise gr.Error(f"{task} failed: {error}") from error
    return (
        gr.update(value=species, visible=task == "Classification"),
        gr.update(value=colored, visible=task == "Colorization"),
        gr.update(value=sentence, visible=task == "Captioning"),
    )


def clear_results(task):
    """Empty the old result so it cannot be mistaken for the current photo or task."""
    return tuple(gr.update(value=None, visible=task == name) for name in TASKS)


def build_app():
    with gr.Blocks(title="Bird Vision", analytics_enabled=False) as app:
        gr.Markdown("# Bird Vision")
        with gr.Row():
            with gr.Column():
                # image_mode=None keeps the file as it is; the pipelines prepare it.
                photo = gr.Image(label="Drop a photo here or click to select",
                                 type="filepath", image_mode=None,
                                 sources=["upload"], height=360)
                task = gr.Radio(TASKS, value=TASKS[0], label="Task")
                run = gr.Button("Run", variant="primary")
            with gr.Column():
                species = gr.Label(label="Species")
                colored = gr.Image(label="Colorized", type="pil", format="png",
                                   buttons=["download", "fullscreen"],
                                   interactive=False, visible=False)
                sentence = gr.Textbox(label="Caption", lines=2, interactive=False,
                                      visible=False)
        results = [species, colored, sentence]
        run.click(run_task, [photo, task], results)
        task.change(clear_results, task, results)
        photo.change(clear_results, task, results)
    return app


if __name__ == "__main__":
    # Reachable from this computer only; one model runs at a time.
    build_app().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7860, share=False,
    )
