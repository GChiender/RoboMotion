def wait_if_crop(module,aux,signal):
    if module is aux and not signal.wait(2):
        raise TimeoutError('primary detector did not finish')
