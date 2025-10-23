from pyriemann_hurricane import RiemannRegressor, synthetic_dataset


def main():
    X, y = synthetic_dataset(n_trials=200)
    model = RiemannRegressor()
    model.fit(X, y)
    print("Train score:", model.score(X, y))


if __name__ == '__main__':
    main()
