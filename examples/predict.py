from pyriemann_hurricane import RiemannRegressor, synthetic_dataset


def main():
    X, y = synthetic_dataset(n_trials=20)
    model = RiemannRegressor()
    model.fit(X, y)
    preds = model.predict(X)
    for i, (p, t) in enumerate(zip(preds, y)):
        print(i, "pred=", p, "true=", t)


if __name__ == '__main__':
    main()
