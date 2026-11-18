from src.cvm_estimator import CVM

cvm = CVM(epsilon=0.8, delta=0.1, stream_size=10000)
test_set = set()

for element in [1, 2, 3, 1, 2, 4, 5, 1, 6, 7,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,44,4,4,1232,123,32,46,546,567,12,324,325,346,452,5,43534,534,5,3,4,4,6,5,234,324,65,54234,2342,234,4,4,4,4,4,4,4,]:
    cvm.process_element(element)
    test_set.add(element)

print("actual unique elements: ", len(test_set))
print(cvm.calculate_estimate())