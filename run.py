import argparse
from filecmp import cmp
from pathlib import Path
from tempfile import TemporaryDirectory

from i2i.predict import predict
from i2i.prepare import prepare
from i2i.validate import validate


ROOT = Path(__file__).resolve().parent


def compare_answers(output):
    for name in ("answer.csv", "answer_extra.csv"):
        if not cmp(ROOT / name, output / name, shallow=False):
            raise SystemExit(f"{name}: есть отличия от версии в репозитории")
        print(f"{name}: файлы совпадают побайтно")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("result"))
    parser.add_argument("--jobs", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Обучить модель и построить выдачу")
    mode.add_argument("--evaluate", action="store_true", help="Оценить модель на последних сутках")
    mode.add_argument("--check", action="store_true", help="Проверить CSV в папке --output")
    mode.add_argument("--saved-model", action="store_true", help="Использовать готовую модель (по умолчанию)")
    mode.add_argument("--reproduce", action="store_true", help="Пересчитать оба CSV и сравнить с исходными")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.check:
        validate(args.data, args.output)
        print("OK")
        return

    if args.reproduce and args.output.resolve() == ROOT:
        parser.error("Для сравнения укажите папку вывода вне корня репозитория")
    model = ROOT / "model.cbm"
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output) as folder:
        work = Path(folder)
        prepare(args.data, work, historical=args.train or args.evaluate, inference=not args.evaluate)
        if args.train or args.evaluate:
            from i2i.train import evaluate, train

            if args.train:
                model = train(work, args.output, args.jobs)
            evaluate(work, model, args.jobs)
        if not args.evaluate:
            predict(args.data, work, args.output, model, args.jobs)
            if args.reproduce:
                compare_answers(args.output)


if __name__ == "__main__":
    main()
