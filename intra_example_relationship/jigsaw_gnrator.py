from PIL import Image, ImageDraw
import random
import os


def create_jigsaw_puzzle(
    input_path,
    output_path="jigsaw1.png",
    new_size=(32, 32),
    rows=3,
    cols=3,
    draw_grid=True,
    seed=42
):
    """
    Creates a shuffled jigsaw puzzle from an input image.

    Parameters:
        input_path: path to the input image
        output_path: path where the puzzle image will be saved
        new_size: final resized image size, for example (256, 256)
        rows: number of tile rows
        cols: number of tile columns
        draw_grid: whether to draw lines between puzzle pieces
        seed: random seed for reproducibility
    """

    random.seed(seed)

    # Load and resize image
    image = Image.open(input_path).convert("RGB")
    image = image.resize(new_size)

    width, height = new_size

    tile_width = width // cols
    tile_height = height // rows

    # Crop image into tiles
    tiles = []

    for row in range(rows):
        for col in range(cols):
            left = col * tile_width
            upper = row * tile_height
            right = left + tile_width
            lower = upper + tile_height

            tile = image.crop((left, upper, right, lower))
            tiles.append(tile)

    # Shuffle tiles
    shuffled_tiles = tiles.copy()
    random.shuffle(shuffled_tiles)

    # Create empty output image
    puzzle = Image.new("RGB", new_size)

    # Paste shuffled tiles back
    index = 0

    for row in range(rows):
        for col in range(cols):
            x = col * tile_width
            y = row * tile_height

            puzzle.paste(shuffled_tiles[index], (x, y))
            index += 1

    # Optional: draw grid lines
    if draw_grid:
        draw = ImageDraw.Draw(puzzle)

        for col in range(1, cols):
            x = col * tile_width
            draw.line((x, 0, x, height), fill="black", width=2)

        for row in range(1, rows):
            y = row * tile_height
            draw.line((0, y, width, y), fill="black", width=2)

    puzzle.save(output_path)

    print(f"Jigsaw puzzle saved to: {output_path}")


# ----------------------------------------------------
# Example usage
# ----------------------------------------------------

create_jigsaw_puzzle(
    input_path="original.png",
    output_path="jigsaw3.png",
    new_size=(128, 128),
    rows=3,
    cols=3,
    draw_grid=True
)