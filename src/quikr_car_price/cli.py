"""Command-line interface for training and predicting car prices."""
import argparse
import json

from quikr_car_price.modeling import load_model, predict_price, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Quikr used-car price prediction")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate models")
    train.add_argument("--data", default="data/quikr_car.csv")
    train.add_argument("--output-dir", default="models")
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--random-state", type=int, default=42)
    predict = commands.add_parser("predict", help="Predict one car listing")
    predict.add_argument("--model", default="models/car_price_pipeline.joblib")
    predict.add_argument("--name", required=True)
    predict.add_argument("--company", required=True)
    predict.add_argument("--year", required=True, type=int)
    predict.add_argument("--kms-driven", required=True, type=float)
    predict.add_argument("--fuel-type", required=True)
    args = parser.parse_args()
    if args.command == "train":
        print(json.dumps(train_model(args.data, args.output_dir, args.test_size, args.random_state), indent=2))
    else:
        model = load_model(args.model)
        value = predict_price(model, {
            "name": args.name, "company": args.company, "year": args.year,
            "kms_driven": args.kms_driven, "fuel_type": args.fuel_type,
        })[0]
        print(f"Estimated listing price: ₹{value:,.0f}")


if __name__ == "__main__":
    main()
