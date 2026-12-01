import record_showcase

def main():
    cases = record_showcase.DEFAULT_SHOWCASE_CASES
    record_showcase.DEFAULT_SHOWCASE_CASES = [cases[1], cases[9]]
    record_showcase.main()

if __name__ == '__main__':
    main()
