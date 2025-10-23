from pyriemann_hurricane import load_hurdat2_year


def main():
    # Replace path with your local HURDAT2 filename
    path = '/path/to/hurdat2-1851-2021-052922.txt'
    X, y, meta = load_hurdat2_year(path, year=2021, n_times=50)
    print('Loaded', X.shape[0], 'storms for 2021')
    for m in meta[:5]:
        print(m)


if __name__ == '__main__':
    main()
