"""Label keypoints in a browser and save their original image pixel coordinates."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from typing import TypedDict
import webbrowser


class Keypoint(TypedDict):
    """A zero-based pixel measured from the top-left of the displayed image."""

    x: int
    y: int
    label: str


class Annotations(TypedDict):
    image: str
    keypoints: list[Keypoint]


def parse_keypoints(data: object) -> list[Keypoint]:
    if not isinstance(data, list):
        raise ValueError("Expected a list of keypoints.")
    keypoints: list[Keypoint] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Expected a keypoint object.")
        x, y, label = item.get("x"), item.get("y"), item.get("label")
        if type(x) is not int or type(y) is not int or min(x, y) < 0:
            raise ValueError("Keypoints need non-negative integer pixel coordinates.")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Each keypoint needs a label.")
        keypoints.append({"x": x, "y": y, "label": label.strip()})
    return keypoints


def load_keypoints(output: Path, image: Path) -> list[Keypoint]:
    try:
        data: object = json.loads(output.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(data, dict) or not isinstance(data.get("image"), str):
        raise ValueError("Expected an annotation file with an image path.")
    if (output.parent / data["image"]).resolve() != image.resolve():
        raise ValueError("The output file contains annotations for another image.")
    return parse_keypoints(data.get("keypoints"))


def save_annotations(output: Path, annotations: Annotations) -> None:
    # Write beside the destination so replacing it is atomic.
    destination = output.resolve()
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(annotations, temporary, indent=2)
            temporary.write("\n")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def make_handler(image: Path, image_type: str, output: Path) -> type[BaseHTTPRequestHandler]:
    page = Path(__file__).with_name("keypoint_editor.html").read_bytes()
    image_reference = os.path.relpath(image, output.parent)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, content_type: str, length: int | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()

        def check_host(self) -> bool:
            assert isinstance(self.server, ThreadingHTTPServer)
            port = self.server.server_port
            if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return True
            self.send_error(HTTPStatus.FORBIDDEN)
            return False

        def do_GET(self) -> None:
            if not self.check_host():
                return
            if self.path == "/":
                self.respond("text/html; charset=utf-8", len(page))
                self.wfile.write(page)
            elif self.path == "/image":
                with image.open("rb") as source:
                    self.respond(image_type, os.fstat(source.fileno()).st_size)
                    shutil.copyfileobj(source, self.wfile)
            elif self.path == "/annotations":
                try:
                    keypoints = load_keypoints(output, image)
                except (OSError, ValueError) as error:
                    self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
                    return
                state = json.dumps({"image": image.name, "output": output.name, "keypoints": keypoints}).encode()
                self.respond("application/json", len(state))
                self.wfile.write(state)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self.check_host():
                return
            if self.path != "/annotations":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8 * 1024 * 1024:
                    raise ValueError("Invalid annotation payload size.")
                keypoints = parse_keypoints(json.loads(self.rfile.read(length)))
            except ValueError as error:
                self.send_error(HTTPStatus.BAD_REQUEST, str(error))
                return
            try:
                save_annotations(output, {"image": image_reference, "keypoints": keypoints})
            except OSError as error:
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
                return
            self.respond("application/json", 2)
            self.wfile.write(b"{}")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_path", type=Path, help="Path to a browser-readable raster image")
    parser.add_argument("--output-path", type=Path, default=Path("keypoints.json"), help="JSON file to autosave")
    parser.add_argument("--no-browser", action="store_true", help="Print the editor URL without opening it")
    args = parser.parse_args()
    image: Path = args.image_path.absolute()
    output: Path = args.output_path.absolute()
    image_type, _ = mimetypes.guess_type(image.name)
    if not image.is_file():
        parser.error(f"Image does not exist: {image}")
    if image_type is None or not image_type.startswith("image/") or image_type == "image/svg+xml":
        parser.error("Use a browser-readable raster image such as PNG, JPEG, or WebP.")
    if image.resolve() == output.resolve():
        parser.error("The output path cannot be the image path.")
    try:
        load_keypoints(output, image)
        output.parent.mkdir(parents=True, exist_ok=True)
        handler = make_handler(image, image_type, output)
    except (OSError, ValueError) as error:
        parser.error(f"{output}: {error}")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8080), handler)
    except OSError as error:
        parser.exit(1, f"Could not listen on 127.0.0.1:8080: {error}\n")
    with server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Open {url} to label {image.name}. Saving to {output}.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
