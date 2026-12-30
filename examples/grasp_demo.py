"""Run a JAKA Zu 5 grasp demo. Use 'two --help' or 'three --help' for options."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gripper",
        choices=("two", "three"),
        help="D435-guided grasp with a parallel (two) or rotary soft (three) gripper",
    )
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.gripper == "two":
        from d435_vision_grasp_demo import main as run_demo
    else:
        from jaka_zu5_soft_grasp_demo import main as run_demo
    run_demo(args.options)


if __name__ == "__main__":
    main()
